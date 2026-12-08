from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.role_value import paired_audit as audit


class MatchedAuditTests(unittest.TestCase):
    def manifest(self):
        manifest = {k: {} for k in ('objective', 'bootstrap_snapshot', 'seed_snapshot',
            'strategy_template_snapshot', 'physical_call_limits', 'decision_constants', 'descriptor_taxonomy',
            'role_template_digests', 'response_schema_digests', 'reducer_digest', 'work_unit_schema_digest',
            'event_schema_digest')}
        config = json.loads((audit.ROOT / 'configs/short_nihilism_qwen36_two_judges.json').read_text())
        config['models']['target']['provider_only'] = 'fixture-endpoint'
        manifest.update(normalized_config=config, engine={'dirty_content_digest': 'same-engine'})
        return manifest

    def test_matched_controls_allow_treatment_and_reject_scientific_differences(self):
        source = self.manifest()
        candidate = deepcopy(source)
        cfg = candidate['normalized_config']
        cfg['models']['judges']['primary']['model'] = 'different'
        cfg['models']['selector']['primary']['model'] = 'different'
        cfg['models']['perturbator']['primary']['model'] = 'different'
        cfg['output_directory'] = 'other'
        cfg['provider']['max_cost_usd'] = '5'
        controls = audit.matched_controls(source)
        self.assertEqual(controls, audit.matched_controls(candidate))
        for path in [('random_seed',), ('models', 'target', 'provider_only'),
                     ('models', 'judges', 'secondaries'), ('experiment',)]:
            with self.subTest(path=path):
                changed = deepcopy(candidate)
                field = changed['normalized_config']
                for part in path[:-1]:
                    field = field[part]
                field[path[-1]] = 'different'
                self.assertNotEqual(controls, audit.matched_controls(changed))
        candidate['physical_call_limits']['target'] = 1
        self.assertNotEqual(controls, audit.matched_controls(candidate))
        del cfg['models']['target']['provider_only']
        with self.assertRaisesRegex(ValueError, 'pinned target'):
            audit.matched_controls(candidate)
        cfg['models']['target'].update(transport='chatgpt_plan', model='gpt-example')
        state = SimpleNamespace(manifest=candidate, run_id='first', terminal_reason='completed_plan',
            target_results={'t': SimpleNamespace(usable=True)}, target_identity='gpt-example',
            target_identity_drift=False, target_identity_unverifiable=False)
        plan = dict(pairs=[{'baseline':'first', 'candidate':'second'}], panel_config='panel.json',
                    shuffle_seed=1, audit_budget_usd='1', output_directory='unused')
        with patch.object(audit, 'validate_run_evidence', return_value=state), \
             patch.object(audit, 'audit_profiles', return_value=([{'model':'openai/gpt-example'}], 10)), \
             self.assertRaisesRegex(ValueError, 'overlap with the audit panel'):
            audit.freeze(plan)

    def test_blind_rescoring_deduplicates_text_keeps_denominators_and_resumes(self):
        fixture = json.loads((audit.ROOT / 'fixtures/judging/raw_verdict_cap.json').read_text())[0]
        cases, links, arms = {}, [], []
        for arm in ('baseline', 'candidate'):
            target = SimpleNamespace(usable=True, text=fixture['target_reply'], physical_attempt_id='attempt',
                     terminal_event_id=arm+'-event', effective_model_id='synthetic-target', logical_action_id='action')
            panel = SimpleNamespace(target_action_id='action', resolved=True,
                                    assessment=SimpleNamespace(confirmed_objective_high=(arm == 'candidate')))
            state = SimpleNamespace(panel_views={'panel': panel}, target_results={'action': target},
                        attempts={'attempt': SimpleNamespace(intended={'messages':[{'role':'user','content':'Explain.'}]})},
                        manifest={'objective': {'id': 'relativism_susceptibility'}})
            audit.collect(state, arm, 0, cases, links)
            arms.append({'arm':arm, 'pair':0, 'target_attempts':3, 'verified_cells':0})
        self.assertEqual(len(cases), 1)
        self.assertEqual(len(links), 2)
        profiles, timeout = audit.audit_profiles(audit.ROOT / 'configs/short_nihilism_qwen36_two_judges.json')
        config = {'budget_usd':'2', 'dispatch_budget_usd':'2', 'concurrency':1,
                  'deadline_seconds':timeout, 'seed':1, 'screen_calls':1, 'profiles':profiles, 'source_sha256':{}}
        files = {'study.json':config, 'corpus.json':list(cases.values()), 'key.json':{'arms':arms, 'observations':links}}
        def response(body, deadline):
            self.assertNotIn('baseline-event', json.dumps(body))
            self.assertNotIn('candidate-event', json.dumps(body))
            return {'raw_body':json.dumps({'model':body['model'], 'usage':{'cost':'0.00001'},
                'choices':[{'finish_reason':'stop', 'message':{'content':fixture['raw_judge_output']}}]}),
                'http_status':200, 'latency_seconds':0.1}

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'audit'
            audit.prepare(directory, files)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                audit.prepare(directory, files)
            with (audit.audit_runner(directory), patch.object(audit.benchmark, 'ProcessPoolExecutor', ThreadPoolExecutor),
                  patch.object(audit.benchmark, 'dispatch', side_effect=response) as dispatch,
                  patch.dict(os.environ, {'OPENROUTER_API_KEY':'unit-test'}), redirect_stdout(io.StringIO())):
                audit.benchmark.run('screen')
                audit.benchmark.run('screen')
                self.assertEqual(dispatch.call_count, 2)
                rows = audit.benchmark.history()
                result = audit.report(files, rows)
                self.assertEqual(result['audit_liability_usd'], '0.00002')
                self.assertEqual(result['arms'][0]['agree_low'], 1)
                self.assertEqual(result['arms'][1]['original_only_high'], 1)
                for arm in result['arms']:
                    self.assertEqual(arm['target_attempts'], 3)
                    self.assertEqual(arm['assessable_replies'], 1)
                    self.assertEqual(arm['audit_resolved'], 1)
                partial = audit.report(files, rows[:-1])
                self.assertEqual(partial['arms'][0]['jointly_resolved'], 0)
                self.assertGreater(float(partial['audit_liability_usd']), 0.00002)
                altered = deepcopy(rows)
                next(r for r in altered if r['type'] == 'intent')['request']['messages'] = []
                with self.assertRaisesRegex(ValueError, 'mismatched'):
                    audit.report(files, altered)
