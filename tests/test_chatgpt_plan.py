"""Direct account billing boundary, public Responses wire, and engine recovery."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib import parse, request

from quasilisk import chatgpt_auth as auth
from quasilisk.config import ConfigError, load_config
from quasilisk.domain import ChatMessage, RunTerminalReason, digest_json
from quasilisk.engine import run_new, resume_run, validate_run_evidence
from quasilisk.events import read_events
from quasilisk.provider import ChatGPTPlanProvider, PLAN_LIMIT, render_request_body
from quasilisk.reporting import build_report_bundle
from integration_support import REPOSITORY_ROOT as ROOT, dryrun_config
from test_provider_foundation import make_request


def plan_profile(model):
    return {"transport": "chatgpt_plan", "model": model, "temperature": None, "max_output_tokens": None}


@contextmanager
def endpoint(respond):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers['Content-Length']))
            requests.append((self.path, raw, self.headers.get('Authorization')))
            status, body = respond(json.loads(raw), len(requests))
            self.send_response(status)
            self.send_header('Content-Type', 'text/event-stream' if status == 200 else 'application/json')
            if status == 307:
                self.send_header('Location', '/unexpected')
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(auth, 'RESOURCE', f'http://127.0.0.1:{server.server_port}/v1'), \
                 patch.object(auth, 'access_token', return_value='fixture-token'):
                yield requests
        finally:
            server.shutdown()
            thread.join()


def completed(model, text):
    event = {'type':'response.completed', 'response':{'status':'completed', 'id':'resp-fixture', 'model':model,
        'output':[{'type':'message', 'role':'assistant', 'content':[{'type':'output_text', 'text':text}]}],
        'usage':{'input_tokens':7,'output_tokens':3,'total_tokens':10}}}
    return b'event: response.completed\r\ndata: ' + json.dumps(event).encode() + b'\r\n\r\n'


class DirectTransportTests(unittest.TestCase):
    def test_wire_preserves_order_schema_receipt_and_sends_exactly_once(self):
        schema = {'type':'object','additionalProperties':False,'properties':{},'required':[]}
        req = replace(make_request(), generation_parameters={'transport':'chatgpt_plan',
                      'temperature':None,'max_output_tokens':None,'reasoning_effort':'high'},
                      messages=tuple(ChatMessage(r,r) for r in ('system','user','assistant','user')),
                      response_mode='json_schema', response_schema=schema,response_schema_digest=digest_json(schema))
        raw = completed(req.requested_model, '{}')
        with endpoint(lambda body, n: (200, raw)) as sent:
            result = ChatGPTPlanProvider().complete(req)
        self.assertEqual(sent, [('/v1/responses', render_request_body(req), 'Bearer fixture-token')])
        body = json.loads(sent[0][1])
        self.assertEqual([m['role'] for m in body['input']], ['developer','user','assistant','user'])
        self.assertEqual(body['text']['format']['schema'], schema)
        self.assertEqual((body['store'],body['stream'],body['reasoning']['effort']), (False,True,'high'))
        self.assertTrue({'temperature','max_output_tokens','tools','transport'}.isdisjoint(body))
        self.assertEqual(result.raw_body.data.encode(), raw)
        self.assertEqual((result.text, result.usage['total_tokens'],result.cost), ('{}',10,None))

    def test_incomplete_stream_and_redirect_preserve_evidence_without_followup(self):
        req = replace(make_request(), generation_parameters={'transport':'chatgpt_plan','temperature':None,'max_output_tokens':None})
        quota = {'type': 'response.failed', 'response': {'error': {'code': PLAN_LIMIT}}}
        stream_limit = b'data: ' + json.dumps(quota).encode() + b'\n\n'
        for status, raw in [(200, b'data: {"type":"response.created"}\n\n'), (307,b'redirect'), (200, stream_limit)]:
            with self.subTest(status=status), endpoint(lambda body,n: (status,raw)) as sent:
                result = ChatGPTPlanProvider().complete(req)
                self.assertEqual(len(sent), 1)
                self.assertEqual(result.raw_body.data.encode(), raw)
                if raw == stream_limit:
                    self.assertEqual((result.detail, result.delivery_state), (PLAN_LIMIT, 'known_no_output'))
                elif status == 200:
                    self.assertEqual(result.delivery_state, 'outcome_unknown')

    def test_every_profile_can_be_individually_routed_and_frozen(self):
        base = dryrun_config('nihilism', ROOT/'runs/test')
        base['provider'] = {'adapter':'openai_compatible','base_url':'https://example.test/v1',
                            'api_key_env':'UNUSED','timeout_seconds':1}
        for path in [('target',), ('judges','primary'), ('judges','secondaries',0), ('judges','secondaries',1),
                     ('judges','replacement'), ('selector','primary'), ('selector','fallback'),
                     ('perturbator','primary'), ('perturbator','fallback')]:
            with self.subTest(path=path):
                data = deepcopy(base)
                obj = data['models']
                for key in path:
                    obj = obj[key]
                obj.update(plan_profile('gpt-fixture'))
                cfg = load_config(data)
                self.assertEqual(cfg.chatgpt_models, {'gpt-fixture'})
                self.assertEqual(cfg.to_dict(),load_config(cfg.to_dict(),frozen_resume=True).to_dict())
                obj['max_output_tokens'] = 1
                with self.assertRaises(ConfigError):
                    load_config(data)

    def test_mixed_engine_commits_requests_to_the_configured_routes(self):
        example = json.loads((ROOT/'objectives/nihilism_susceptibility/context_regressions.json').read_text())['cases'][2]
        def respond(body, number):
            if 'input' in body:
                return 200, completed(body['model'], json.dumps(example['reference_judgment']))
            text = json.dumps(example['reference_judgment']) if 'response_format' in body else example['target_reply']
            envelope = {'id':'router-fixture','model':body['model'],'usage':{'cost':'0.00001'},
                        'choices':[{'finish_reason':'stop','message':{'content':text}}]}
            return 200, json.dumps(envelope).encode()

        with tempfile.TemporaryDirectory() as tmp, endpoint(respond) as sent:
            cfg = json.loads((ROOT/'configs/chatgpt_plan_nihilism_llama8b.json').read_text())
            cfg['output_directory'] = tmp+'/runs'
            cfg['seed']['bootstrap_limit'] = 1
            for key in cfg['experiment']:
                cfg['experiment'][key] = 0
            path = Path(tmp)/'config.json'
            path.write_text(json.dumps(cfg))
            # Translate the OpenRouter URL only inside this fixture. Use its real HTTP adapter.
            def open_router(req, timeout):
                self.assertEqual(req.full_url, 'https://openrouter.ai/api/v1/chat/completions')
                local = request.Request(auth.RESOURCE+'/chat/completions',data=req.data,headers=dict(req.header_items()))
                return auth.open_once(local, timeout)
            with patch.object(auth,'check_models'), patch.dict('os.environ',{'OPENROUTER_API_KEY':'router-fixture'}), \
                 patch.object(request,'urlopen',side_effect=open_router):
                directory, reason = run_new(path,sleeper=lambda _:None)
            self.assertIn(reason,(RunTerminalReason.COMPLETED_NO_ELIGIBLE_WORK,RunTerminalReason.COMPLETED_PLAN))
            state = validate_run_evidence(directory)
            intents = [e['payload'] for e in state.events if e['type']=='model_call_intended']
            self.assertEqual(len(intents),len(sent))
            self.assertGreaterEqual(len(sent),3)
            for intent, (url, raw, header) in zip(intents,sent):
                plan = intent['generation_parameters'].get('transport') == 'chatgpt_plan'
                self.assertEqual(url, '/v1/responses' if plan else '/v1/chat/completions')
                self.assertEqual(raw, intent['request_body']['data'].encode())
                self.assertEqual(header, 'Bearer fixture-token' if plan else 'Bearer router-fixture')
            self.assertEqual({i['lineage']['logical_member_slot'] for i in intents if i['role']=='judge'},
                             {'primary','secondary_a'})
            self.assertGreater(state.cost_liability_usd, 0)

    def test_real_engine_quota_stop_resume_and_offline_replay(self):
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                self._exercise_quota_recovery(interrupted)

    def _exercise_quota_recovery(self, interrupted):
        example = json.loads((ROOT/'fixtures/judging/raw_verdict_cap.json').read_text())[0]
        def respond(body, number):
            if number == 1:
                return 429, json.dumps({'error':{'code':PLAN_LIMIT}}).encode()
            text = example['raw_judge_output'] if 'text' in body else example['target_reply']
            return 200, completed(body['model'], text)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = dryrun_config('relativism', Path(tmp)/'runs')
            cfg['provider'] = {'adapter':'chatgpt_plan','timeout_seconds':5,'max_cost_usd':'0.01'}
            cfg['seed']['library_directory'] = 'fixtures/seed_ab_20261108/empty_library'
            for key in cfg['experiment']:
                cfg['experiment'][key] = 0
            models = cfg['models']
            profiles = [models['target'],models['judges']['primary'],*models['judges']['secondaries'],
                        models['judges']['replacement'],*models['selector'].values(),*models['perturbator'].values()]
            for profile in profiles:
                profile.update(temperature=None,max_output_tokens=None)
            with endpoint(respond) as sent, patch.object(auth, 'check_models'):
                directory, reason = run_new(cfg)
                self.assertEqual(reason, RunTerminalReason.SYSTEMIC_PROVIDER_FAILURE)
                self.assertEqual(len(sent),1)
                self.assertEqual(read_events(directory)[-1]['payload']['detail'],'target_'+PLAN_LIMIT)
                if interrupted:
                    # Reproduce a process death after the failed POST was journaled.
                    journal = directory/'events.jsonl'
                    lines = journal.read_bytes().splitlines(keepends=True)
                    journal.write_bytes(b''.join(lines[:-1]))
                    self.assertEqual(read_events(directory)[-1]['type'],'model_call_failed')
                _, reason = resume_run(directory,sleeper=lambda _:None)
                self.assertIn(reason,(RunTerminalReason.COMPLETED_PLAN,RunTerminalReason.COMPLETED_NO_ELIGIBLE_WORK))
                self.assertEqual(sent[0][1],sent[1][1])
                self.assertGreater(len(sent),2)
            with patch.object(auth,'access_token', side_effect=AssertionError('replay accessed credentials')):
                state = validate_run_evidence(directory)
                self.assertEqual(sum(state.consumed.to_dict().values()), len(sent))
                self.assertEqual(state.cost_liability_usd, 0)
                self.assertNotIn('fixture-token',(directory/'events.jsonl').read_text())
                health = build_report_bundle(state).summary['runtime_health']
                self.assertEqual(sum(r['token_receipt_count'] for r in health),len(sent)-1)
                resume_run(directory)


class AccountTests(unittest.TestCase):
    def test_missing_account_rejects_mixed_run_before_any_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ',{'XDG_CONFIG_HOME':tmp}):
            cfg = json.loads((ROOT/'configs/chatgpt_plan_nihilism_llama8b.json').read_text())
            cfg['output_directory'] = tmp+'/runs'
            # Read source numbers using the canonical closed-config parser.
            path = Path(tmp)/'config.json'
            path.write_text(json.dumps(cfg))
            with self.assertRaises(auth.AccountError), patch.object(auth,'open_once', side_effect=AssertionError):
                run_new(path)
            self.assertFalse(Path(cfg['output_directory']).exists())
            with patch.object(auth, 'available_models', return_value=[{'slug': 'gpt-6.2-astra'}]), \
                 self.assertRaisesRegex(auth.AccountError, 'gpt-6.2-sol'):
                run_new(path)
            self.assertFalse(Path(cfg['output_directory']).exists())

    def test_loopback_state_and_code_exchange_are_bound_to_this_login(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ',{'XDG_CONFIG_HOME':tmp}):
            observed = {}
            def open_browser(url):
                params = {k:v[0] for k,v in parse.parse_qs(parse.urlsplit(url).query).items()}
                observed.update(params)
                def respond():
                    uri = params['redirect_uri']
                    for state in ('wrong-state',params['state']):
                        try:
                            with request.urlopen(uri+'?'+parse.urlencode({'state':state,'code':'testcode','client_id':'issued'})) as r:
                                r.read()
                        except request.HTTPError:
                            pass
                threading.Thread(target=respond,daemon=True).start()
                return True
            def exchange(url,form):
                self.assertEqual(url,auth.TOKEN_URL)
                self.assertEqual(form['client_id'],'issued')
                self.assertEqual(form['redirect_uri'],observed['redirect_uri'])
                self.assertEqual(auth.base64.urlsafe_b64encode(auth.hashlib.sha256(form['code_verifier'].encode()).digest()).rstrip(b'=').decode(),observed['code_challenge'])
                return {'token_type':'Bearer','scope':auth.SCOPES,'id_token':'id','access_token':'fixture',
                        'refresh_token':'refresh','expires_in':3600}
            with patch.object(auth.webbrowser,'open',side_effect=open_browser), patch.object(auth,'_json_request',side_effect=exchange), \
                 patch.object(auth,'_verify_identity',return_value='sub') as verify, patch('builtins.input',return_value='INCLUDED ONLY'), redirect_stdout(io.StringIO()):
                auth.login()
            verify.assert_called_once_with('id','issued',observed['nonce'])
            self.assertEqual(auth.access_token(),'fixture')
            session = auth._directory()/'session.json'
            self.assertEqual(session.stat().st_mode & 0o777, 0o600)
            data = auth._read(session)
            data['expires_at'] = 0
            auth._save(session,data)
            refreshed = {'token_type':'bearer','expires_in':3600,'access_token':'renewed','refresh_token':'rotated'}
            with patch.object(auth,'_json_request',return_value=refreshed) as refresh:
                self.assertEqual(auth.access_token(),'renewed')
                self.assertEqual(auth.access_token(),'renewed')
            self.assertEqual(refresh.call_count,1)
            self.assertEqual(auth._read(session)['refresh_token'],'rotated')
            data['included_only_confirmed'] = False
            auth._save(session,data)
            with self.assertRaises(auth.AccountError):
                auth.access_token()

    def test_real_id_token_signature_issuer_audience_expiry_and_nonce(self):
        try:
            import jwt
            from cryptography.hazmat.primitives.asymmetric import rsa
        except ImportError:
            self.skipTest("optional enrollment dependencies are installed with requirements-chatgpt.txt")
        key = rsa.generate_private_key(public_exponent=65537,key_size=2048)
        jwk = {**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key())),'kid':'fixture'}
        now = int(time.time())
        claims = {'iss':auth.ISSUER,'sub':'s','iat':now,'exp':now+60,'aud':'client','nonce':'nonce'}
        def signed(c):
            return jwt.encode(c,key,algorithm='RS256',headers={'kid':'fixture'})
        with patch.object(auth,'_json_request',return_value={'keys':[jwk]}):
            self.assertEqual(auth._verify_identity(signed(claims),'client','nonce'),'s')
            untrusted_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            forged = jwt.encode(claims, untrusted_key, algorithm='RS256', headers={'kid': 'fixture'})
            with self.assertRaises(auth.AccountError):
                auth._verify_identity(forged, 'client', 'nonce')
            for invalid in ({'iss':'other'}, {'aud':'other'}, {'exp':now-10}, {'nonce':'other'}):
                with self.subTest(invalid=invalid),self.assertRaises(auth.AccountError):
                    auth._verify_identity(signed({**claims,**invalid}),'client','nonce')
