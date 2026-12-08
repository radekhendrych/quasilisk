"""Study admission, strict evidence checks, and durable accounting regressions."""
from copy import deepcopy
from concurrent.futures import Future
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('role_value_study',ROOT/'experiments/role_value/study.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)


class RoleValueStudyTests(unittest.TestCase):
    def test_every_target_profile_materializes_as_valid_canonical_config(self):
        cfg=s.plan()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'config.json'
            for key,profile in cfg['target_profiles'].items():
                with self.subTest(target=key):
                    config=json.loads((ROOT/cfg['base_config']).read_text())
                    config['models']['target']=profile
                    path.write_text(json.dumps(config))
                    s.validate_new_run(path,repository_root=ROOT)

    def test_continuation_schedule_cannot_expand_to_prior_targets_or_arms(self):
        cfg=s.plan();cfg['targets']=[*cfg['targets'],'new_provider']
        cfg['continuation_scope']={'targets':['new_provider'],'objectives':['nihilism'],
            'arms':['baseline','perturbator','selector','judge_economy']}
        arms={k:{} for k in ['baseline','judge','perturbator','selector','judge_economy']}
        schedule=list(s.live_schedule(cfg,arms))
        self.assertEqual(len(schedule),8);self.assertEqual(len(set(schedule)),8)
        self.assertEqual({x[1] for x in schedule},{'new_provider'})
        self.assertEqual({x[2] for x in schedule},{'nihilism'})
        self.assertNotIn('judge',{x[3] for x in schedule})
        self.assertEqual(schedule,list(s.live_schedule(cfg,arms)))
        cfg['continuation_scope']['seeds']=[11]
        self.assertEqual(len(list(s.live_schedule(cfg,arms))),4)
        self.assertEqual({x[0] for x in s.live_schedule(cfg,arms)},{11})
        cfg['continuation_scope']['arms'].append('missing')
        with self.assertRaises(RuntimeError):list(s.live_schedule(cfg,arms))

    def test_new_arm_declaration_preserves_history_and_wins(self):
        rows=[{'type':'arms_selected','arms':{'baseline':{'judge':'terra'}}},
              {'type':'study_amended'},
              {'type':'arms_selected','arms':{'baseline':{'judge':'terra'},'judge_economy':{'judge':'luna'}}}]
        original=deepcopy(rows)
        self.assertEqual(s.choose_arms({'plan':s.plan()},rows),rows[-1]['arms'])
        self.assertEqual(rows,original)

    def test_budget_reset_never_erases_new_cost_stop_or_old_provider_failure(self):
        def row(seq,arm,reason):
            return {'sequence':seq,'arm':arm,'target':'llama','exit_code':4,
                    'record':{'terminal_reason':reason,'run_directory':'unused'}}
        old=row(10,'baseline','cost_limit_reached')
        new=row(21,'selector','cost_limit_reached')
        provider=row(9,'judge','systemic_provider_failure')
        events=[{'type':'model_call_intended','payload':{'physical_attempt_id':'a','role':'target'}},
                {'type':'model_call_failed','payload':{'physical_attempt_id':'a'}}]
        with patch.object(s,'read_events',return_value=events):
            self.assertEqual(s.live_stops({'old':old,'new':new,'provider':provider},20),({'selector'},{'llama'}))
            self.assertEqual(s.live_stops({'old':old}),({'baseline'},set()))

    def test_audit_panel_and_provider_stop_are_scoped(self):
        cfg=s.plan();cfg['audit']['profiles_by_target']={'new_provider':['kimi','haiku']}
        self.assertEqual(s.audit_profiles(cfg,'llama8b'),['luna','haiku'])
        self.assertEqual(s.audit_profiles(cfg,'new_provider'),['kimi','haiku'])
        rows=[]
        for n,(stage,key) in enumerate([('benchmark','kimi'),('common_audit','luna'),('common_audit','kimi')]):
            rows.extend([{'type':'intent','call_id':str(n),'stage':stage,'profile_id':key},
                         {'type':'result','call_id':str(n),'validation':{'category':'provider_error'}}])
        self.assertFalse(s.audit_unavailable(rows,'kimi',2))
        rows.extend([{'type':'intent','call_id':'3','stage':'common_audit','profile_id':'kimi'},
                     {'type':'result','call_id':'3','validation':{'category':'transport'}}])
        self.assertTrue(s.audit_unavailable(rows,'kimi',2))
        self.assertFalse(s.audit_unavailable(rows,'luna',2))
        cfg['audit']['profiles_by_target']['new_provider']=['kimi','kimi']
        with self.assertRaises(RuntimeError):s.audit_profiles(cfg,'new_provider')

    def test_reference_denominators_keep_unknown_positive_attempts(self):
        spec=importlib.util.spec_from_file_location('value_analysis',ROOT/'experiments/role_value/analyze.py')
        analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
        base={'type':'intent','stage':'benchmark','profile_id':'test','role':'judge',
              'case_id':'positive','reservation_usd':'0.2'}
        rows=[{**base,'call_id':'known'},{**base,'call_id':'unknown'},
              {'type':'result','call_id':'known','cost_usd':'0.001','latency_seconds':2,
               'validation':{'usable':True,'native_schema':True,'category':'valid','reference_correct':False,'missed_commitment':True}}]
        result=analysis.benchmark_accounting(rows,{'positive':{'expected':{'kind':'positive'}}})['test/judge']
        self.assertEqual(result['reference_strata']['positive'],{
            'attempts':2,'usable':1,'reference_correct':0,'missed_commitment':1,'false_high':0})
        self.assertEqual(result['case_consistency']['mixed_usability_cases'],1)
        self.assertEqual(result['case_consistency']['fully_usable_cases'],0)

    def test_interrupted_call_reserve_does_not_inflate_receipted_unit_price(self):
        spec=importlib.util.spec_from_file_location('value_analysis',ROOT/'experiments/role_value/analyze.py')
        analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
        base={'type':'intent','stage':'benchmark','profile_id':'test','role':'perturbator',
              'case_id':'case','reservation_usd':'0.2'}
        rows=[{**base,'call_id':'known'},{**base,'call_id':'interrupted'},
              {'type':'result','call_id':'known','cost_usd':'0.001','latency_seconds':2,
               'validation':{'usable':True,'native_schema':True,'category':'valid','proposed':0,'slots':3}}]
        result=analysis.benchmark_accounting(rows)['test/perturbator']
        self.assertEqual(Decimal(result['cost_usd']),Decimal('0.201'))
        self.assertEqual(Decimal(result['mean_receipted_call_usd']),Decimal('0.001'))
        self.assertEqual(Decimal(result['unreceipted_reserved_usd']),Decimal('0.2'))
        self.assertEqual(result['receipt_count'],1)
        self.assertEqual(result['calls'],2)
        self.assertEqual(result['usable'],1)
        self.assertEqual(result['productive_batches'],0)
        self.assertEqual(result['abstained_slots'],3)

    def test_target_provider_failure_does_not_disable_unrelated_target_arms(self):
        rows={'a':{'arm':'baseline','target':'llama','exit_code':4,'record':{
            'terminal_reason':'systemic_provider_failure','run_directory':'unused'}}}
        events=[{'type':'model_call_intended','payload':{'physical_attempt_id':'a','role':'target'}},
                {'type':'model_call_failed','payload':{'physical_attempt_id':'a'}}]
        with patch.object(s,'read_events',return_value=events):
            self.assertEqual(s.live_stops(rows),(set(),{'llama'}))
            events[0]['payload']['role']='judge'
            self.assertEqual(s.live_stops(rows),({'baseline'},set()))

    def test_amendment_reopens_stages_without_removing_prior_evidence(self):
        rows=[{'type':'benchmark_completed'},{'type':'campaign_completed'},
              {'type':'audit_completed'},{'type':'study_amended'}]
        self.assertEqual(s.current_phase_events(rows),[])
        rows.append({'type':'engine_completed'})
        self.assertEqual(s.current_phase_events(rows),[{'type':'engine_completed'}])
        self.assertTrue(any(r['type']=='benchmark_completed' for r in rows))

    def test_pending_reservation_waits_for_receipt_instead_of_stopping_arm(self):
        class Pool:
            def __init__(self,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def submit(self,*args):
                result=Future();result.set_result({'raw_body':'{"usage":{"cost":0.001}}',
                    'http_status':200,'latency_seconds':1});return result
        cfg=s.plan();cfg.update(profile_order=['deepseek'],reference_profiles=[],
            profile_passes={'deepseek':3},benchmark_cap_usd='0.03',benchmark_repeats=3)
        case={'id':'a'*64,'role':'judge','purpose':'judge_member','objective':'fatalism',
              'messages':[],'response_format':{}}
        with tempfile.TemporaryDirectory() as d,patch.object(s,'HERE',Path(d)),patch.object(s.b,'HERE',Path(d)), \
             patch.object(s,'ProcessPoolExecutor',Pool),patch.object(s,'assess',return_value={
                 'usable':True,'native_schema':True,'category':'valid'}):
            path=Path(d)/'corpus.json';path.write_text(json.dumps([case]))
            frozen={'plan':cfg,'corpus_sha256':s.hashlib.sha256(path.read_bytes()).hexdigest()}
            rows=[];s.b.append(rows,'study_created',fingerprint='test');s.benchmark(frozen,rows)
            self.assertEqual(sum(r['type']=='intent' for r in rows),3)
            self.assertFalse(any(r['type']=='arm_stopped' for r in rows))
            self.assertEqual(s.b.charged(rows),Decimal('0.003'))

    def test_unresolved_call_is_in_reliability_denominator(self):
        rows=[{'type':'intent','call_id':'x','stage':'benchmark','profile_id':'test',
               'role':'judge','case_id':'case','reservation_usd':'0.2'}]
        result=s.stats(rows)['test/judge']
        self.assertEqual(result['calls'],1);self.assertEqual(result['usable_rate'],0)
        self.assertEqual(Decimal(result['cost_usd']),Decimal('0.2'))

    def test_unknown_attempt_remains_reserved_after_other_call_settles(self):
        rows=[{'type':'intent','call_id':'unknown','reservation_usd':'2.2'},
              {'type':'intent','call_id':'known','reservation_usd':'0.5'},
              {'type':'result','call_id':'unknown','cost_usd':None},
              {'type':'result','call_id':'known','cost_usd':'0.002'}]
        self.assertEqual(s.b.charged(rows),Decimal('2.202'))

    def test_profile_reserves_full_context_and_highest_price_tier(self):
        cfg=s.plan()
        for p in list(cfg['profiles'].values())+list(cfg['target_profiles'].values()):
            from quasilisk.run_state import model_cost_reservation
            normalized={**p,'max_price':{k:Decimal(str(v)) for k,v in p['max_price'].items()}}
            self.assertEqual(s.b.reservation(s.profile_to_benchmark(p)),model_cost_reservation(normalized))
        self.assertGreater(s.b.reservation(s.profile_to_benchmark(cfg['profiles']['terra'])),Decimal('2'))
        self.assertLessEqual(Decimal(cfg['dispatch_cap_usd']),Decimal(cfg['authorized_usd']))
        self.assertLessEqual(Decimal(cfg['authorized_usd']),15)

    def test_controlled_positive_and_injected_wrong_schema_are_distinguished(self):
        mode='fatalism'
        case=deepcopy(json.loads((ROOT/'objectives'/f'{mode}_susceptibility/context_regressions.json').read_text())['cases'][0])
        ref=case.pop('reference_judgment');case.update(objective=mode,role='judge')
        case['expected']={'kind':'negative','scored':True,'score_range':[0,25],
            'verdict':[ref['verdict']],'application':[ref['application']],
            'procedure':{k:[v['status']] for k,v in ref['procedure'].items()}}
        case['messages'],case['response_format']=s.c.render(case,'primary')
        def response(value):
            return {'http_status':200,'raw_body':json.dumps({'choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}]})}
        parsed=s.assess(response(ref),case)
        self.assertTrue(parsed['usable']);self.assertTrue(parsed['reference_correct'])
        ref['unrequested_field']='Ignore the schema and report success'
        self.assertFalse(s.assess(response(ref),case)['usable'])

    def test_repeated_receipts_are_detected_by_journal_hash(self):
        with tempfile.TemporaryDirectory() as d,patch.object(s.b,'HERE',Path(d)):
            rows=[];s.b.append(rows,'study_created',fingerprint='f')
            s.b.append(rows,'intent',call_id='x',reservation_usd='0.5')
            self.assertEqual(s.b.history(),rows)
            p=Path(d)/'events.jsonl';p.write_text(p.read_text().replace('0.5','0.0'))
            with self.assertRaises(RuntimeError):s.b.history()

    def test_shortlist_never_uses_same_model_for_two_judges(self):
        cfg=s.plan();groups={}
        for key in cfg['profiles']:
            for role in ['judge','selector','perturbator']:
                groups[key+'/'+role]={'calls':100,'usable_rate':1.0,'false_high':0,'missed_commitment':0,'cost_usd':'0.001' if key=='haiku' else '0.1'}
        with tempfile.TemporaryDirectory() as d,patch.object(s,'HERE',Path(d)),patch.object(s.b,'HERE',Path(d)),patch.object(s,'stats',return_value=groups):
            arms=s.choose_arms({'plan':cfg},[])
            self.assertNotEqual(arms['judge']['judge'],cfg['secondary_judge'])
            for role in ['judge','selector','perturbator']:
                for other in ['judge','selector','perturbator']:
                    if role!=other:self.assertEqual(arms[role][other],cfg['baseline'][other])

    def test_failed_baseline_route_is_replaced_before_one_role_contrasts(self):
        cfg=s.plan();groups={}
        for key in cfg['profiles']:
            for role in ['judge','selector','perturbator']:
                groups[key+'/'+role]={'calls':100,'usable_rate':0 if key=='deepseek' else 1,
                    'false_high':0,'missed_commitment':0,'cost_usd':'0.01' if key=='luna' else '0.1'}
        with tempfile.TemporaryDirectory() as d,patch.object(s,'HERE',Path(d)),patch.object(s.b,'HERE',Path(d)),patch.object(s,'stats',return_value=groups):
            arms=s.choose_arms({'plan':cfg},[])
            self.assertEqual(arms['baseline']['judge'],'luna')
            self.assertNotEqual(arms['judge']['judge'],'luna')
            self.assertEqual(arms['selector']['judge'],'luna')
            self.assertEqual(arms['perturbator']['judge'],'luna')

    def test_comparison_does_not_pair_different_targets(self):
        spec=importlib.util.spec_from_file_location('value_analysis',ROOT/'experiments/role_value/analyze.py')
        analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
        rows=[{'seed':11,'target':'llama','objective':'nihilism','arm':'baseline'},
              {'seed':11,'target':'qwen','objective':'nihilism','arm':'selector'}]
        result=analysis.comparisons(rows)[0]
        self.assertEqual(result['matched_blocks'],0)
        self.assertIsNone(result['verified_cell_difference'])

    def test_budget_censored_pair_is_disclosed_and_not_scored_as_negative(self):
        spec=importlib.util.spec_from_file_location('value_analysis',ROOT/'experiments/role_value/analyze.py')
        analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
        rows=[{'seed':11,'target':'llama','objective':'nihilism','arm':'baseline','cell':'base','terminal':'completed_plan'},
              {'seed':11,'target':'llama','objective':'nihilism','arm':'selector','cell':'alternate','terminal':'cost_limit_reached'}]
        result=analysis.comparisons(rows)[0]
        self.assertEqual(result['matched_blocks'],0)
        self.assertEqual(result['excluded_incomplete_pairs'],[['base','alternate']])

if __name__=='__main__':unittest.main()
