"""Measure physical requests per app-server turn against a local synthetic Responses provider."""
import asyncio
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading

MODEL = 'gpt-5.4'
MOCK_TOKEN = 'quasilisk-local-fixture'
SCHEMA = {'type': 'object', 'properties': {'ok': {'type': 'boolean'}},
          'required': ['ok'], 'additionalProperties': False}
CASES = ('success', 'service_unavailable', 'disconnect', 'advertised_tool', 'unknown_tool')


class MockResponses(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        if self.path != '/v1/responses' or self.headers.get('Authorization') != 'Bearer ' + MOCK_TOKEN:
            self.send_error(403)
            return
        body = self.rfile.read(int(self.headers['Content-Length']))
        request = json.loads(body)
        trace = self.server.trace
        number = len(trace['requests']) + 1
        names = [tool.get('name', tool['type']) for tool in request.get('tools', [])]
        trace['requests'].append({
            'bytes': len(body), 'sha256': sha256(body).hexdigest(),
            'tools': names, 'input_roles': [item.get('role', item.get('type')) for item in request['input']],
            'schema_matched': request.get('text', {}).get('format', {}).get('schema') == SCHEMA,
        })
        trace['events'].append('provider.post')
        case = trace['case'] if number == 1 else 'success'
        if case == 'service_unavailable':
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        if case == 'disconnect':
            return
        if case == 'advertised_tool' and 'get_goal' not in names:
            trace['unsupported_case'] = 'get_goal was not advertised'
            return
        if case in ('advertised_tool', 'unknown_tool'):
            item = {'type': 'function_call', 'id': 'fc_probe', 'call_id': 'call_probe', 'arguments': '{}',
                    'name': 'get_goal' if case == 'advertised_tool' else 'unregistered_probe', 'status': 'completed'}
        else:
            item = {'type': 'message', 'id': f'msg_{number}', 'role': 'assistant', 'phase': 'final_answer',
                    'status': 'completed', 'content': [{'type': 'output_text', 'text': '{"ok":true}', 'annotations': []}]}
        response = {'id': f'resp_{number}', 'object': 'response', 'model': MODEL}
        self.event('response.created', response={**response, 'status': 'in_progress', 'output': []})
        self.event('response.output_item.added', output_index=0, item=item)
        self.event('response.output_item.done', output_index=0, item=item)
        self.event('response.completed', response={**response, 'status': 'completed', 'output': [item],
                   'usage': {'input_tokens': 20, 'output_tokens': 5, 'total_tokens': 25}})
        self.wfile.flush()

    def event(self, kind, **fields):
        self.wfile.write(('data: ' + json.dumps({'type': kind, **fields}) + '\n\n').encode())


def app_command(directory, port):
    settings = {'model_provider': 'quasilisk_mock', 'sqlite_home': directory, 'log_dir': directory,
                'project_doc_max_bytes': 0, 'web_search': 'disabled', 'skills.include_instructions': False,
                'analytics.enabled': False, 'feedback.enabled': False}
    for feature in ('shell_tool', 'apps', 'plugins', 'multi_agent', 'hooks', 'shell_snapshot', 'enable_request_compression'):
        settings['features.' + feature] = False
    provider = {'name': 'Local synthetic model', 'base_url': f'http://127.0.0.1:{port}/v1',
                'env_key': 'QUASILISK_MOCK_TOKEN', 'wire_api': 'responses', 'requires_openai_auth': False,
                'request_max_retries': 0, 'stream_max_retries': 0, 'stream_idle_timeout_ms': 3000,
                'supports_websockets': False}
    settings.update({'model_providers.quasilisk_mock.' + key: value for key, value in provider.items()})
    command = ['codex', 'app-server', '--listen', 'stdio://', '-c', 'mcp_servers={}']
    for key, value in settings.items():
        command.extend(['-c', key + '=' + json.dumps(value)])
    return command


async def run_turn(process, directory, trace):
    def send(message):
        process.stdin.write(json.dumps(message).encode() + b'\n')

    async def receive(key, value):
        while line := await process.stdout.readline():
            packet = json.loads(line)
            method = packet.get('method')
            if method:
                trace['events'].append(method)
            if method and 'id' in packet:
                trace['server_requests'].append(method)
                send({'id': packet['id'], 'error': {'code': -32601, 'message': 'Unsupported by fixture'}})
            if packet.get(key) == value:
                if 'error' in packet:
                    raise RuntimeError(f'Codex RPC rejected {key} {value}, code {packet["error"]["code"]}')
                return packet
        raise RuntimeError('Codex app server exited before the expected reply')

    send({'id': 1, 'method': 'initialize', 'params': {'clientInfo': {'name': 'quasilisk_probe', 'version': '1'},
                                                      'capabilities': {'experimentalApi': True}}})
    await receive('id', 1)
    send({'method': 'initialized', 'params': {}})
    send({'id': 2, 'method': 'thread/start', 'params': {
        'modelProvider': 'quasilisk_mock', 'model': MODEL, 'cwd': directory, 'ephemeral': True,
        'allowProviderModelFallback': False, 'dynamicTools': [], 'environments': [], 'sandbox': 'read-only',
        'approvalPolicy': 'never', 'experimentalRawEvents': True,
        'baseInstructions': 'Return the requested synthetic JSON.', 'developerInstructions': 'A local schema test.'}})
    thread = (await receive('id', 2))['result']['thread']['id']
    send({'id': 3, 'method': 'turn/start', 'params': {
        'threadId': thread, 'model': MODEL, 'environments': [], 'outputSchema': SCHEMA,
        'input': [{'type': 'text', 'text': 'Return the synthetic result.'}]}})
    await receive('id', 3)
    return (await receive('method', 'turn/completed'))['params']['turn']['status']


async def run_case(case):
    trace = {'case': case, 'requests': [], 'events': [], 'server_requests': []}
    with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(('127.0.0.1', 0), MockResponses) as server:
        server.trace = trace
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env = {'PATH': os.environ['PATH'], 'QUASILISK_MOCK_TOKEN': MOCK_TOKEN, 'LANG': 'C.UTF-8',
               'HTTP_PROXY': 'http://127.0.0.1:9', 'HTTPS_PROXY': 'http://127.0.0.1:9',
               'ALL_PROXY': 'http://127.0.0.1:9', 'NO_PROXY': '127.0.0.1,localhost'}
        try:
            process = await asyncio.create_subprocess_exec(*app_command(directory, server.server_port), cwd=directory,
                      env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, limit=4000000)
            try:
                trace['terminal'] = await asyncio.wait_for(run_turn(process, directory, trace), timeout=40)
            finally:
                if process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=3)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.wait()
        finally:
            server.shutdown()
            thread.join()
    return trace


if __name__ == '__main__':
    version = subprocess.check_output(['codex', '--version'], text=True).strip()
    print(json.dumps({'codex': version, 'cases': [asyncio.run(run_case(case)) for case in CASES]}, indent=2))
