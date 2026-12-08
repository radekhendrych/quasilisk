"""Budgeted role benchmark and serial launcher; Quasilisk owns every live run.

Uses canonical prompts, schemas, validators, engine and reducer. Study receipts
are hash-chained in events.jsonl; engine evidence stays in each run's journal.
No study response becomes a target observation or a verified result.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
from decimal import Decimal
import fcntl
import hashlib
import json
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'experiments/judge_reliability'), str(ROOT/'experiments/judge_correctness')]
import benchmark as b
import build_corpus as c
from retest import block
from quasilisk.domain import DomainError, strict_json_loads, validate_json_schema_instance, scientific_key, Verdict, Application, PortfolioIntent
from quasilisk.engine import validate_run_evidence, validate_new_run
from quasilisk.events import read_events
from quasilisk.judging import validate_judge_output, member_assessment_from_output, aggregate_panel_details
from quasilisk.perturbation import make_proposal_slots, parse_proposal_batch
from quasilisk.strategy import build_strategy_evidence_catalog, parse_selector_portfolio
from quasilisk.reporting import build_report_bundle

CONFIG = ROOT/'configs/role_value_study.json'
HERE = ROOT/'runs/role_value_20261207'


def atomic(name, value):
    b.atomic_json(HERE/name, value)


def plan():
    return json.loads(CONFIG.read_text())


def source_hashes():
    paths = [CONFIG, Path(__file__), ROOT/plan()['base_config'], ROOT/'docs/quasilisk_redesign_specification.md', ROOT/'experiments/judge_reliability/benchmark.py', ROOT/'experiments/judge_correctness/build_corpus.py', ROOT/'experiments/judge_reliability/retest.py']
    for folder in ('quasilisk','objectives','schemas','templates'):
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in {'.py','.md','.json'})
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def verify_sources(frozen):
    if source_hashes() != frozen['source_hashes']:
        raise RuntimeError('Frozen experiment inputs changed')
    for row in frozen['historical']:
        if hashlib.sha256((ROOT/row['journal']).read_bytes()).hexdigest() != row['sha256']:
            raise RuntimeError('Historical journal changed')


def profile_to_benchmark(profile):
    return {'model':profile['model'], 'provider_only':profile['provider_only'],
        'prompt_price':str(Decimal(str(profile['max_price']['prompt']))/1000000),
        'completion_price':str(Decimal(str(profile['max_price']['completion']))/1000000),
        'context_length':profile['max_context_tokens'], 'max_tokens':profile['max_output_tokens'],
        'reasoning':{'effort':profile['reasoning_effort']} if 'reasoning_effort' in profile else None,
        'temperature':profile['temperature']}


def historic_row(path, state):
    summary = build_report_bundle(state).summary
    # JSON conversion through the canonical report writer's primitive output.
    summary = json.loads(json.dumps(summary, default=str))
    return {'journal':str((path/'events.jsonl').relative_to(ROOT)),
        'sha256':hashlib.sha256((path/'events.jsonl').read_bytes()).hexdigest(),
        'checkpoint':state.events[-1]['event_hash'], 'calls':state.consumed.to_dict(),
        'liability_usd':str(state.cost_liability_usd),
        'verified_cells':summary['archive_status']['verified_cell_count'],
        'terminal_reason':state.terminal_reason.value if state.terminal_reason else None}


def prepare():
    if (HERE/'frozen.json').exists() or (HERE/'events.jsonl').exists():
        raise RuntimeError('Study already frozen')
    cfg=plan(); cases=[]; historical=[]
    for case in c.controlled():
        case=deepcopy(case); case['purpose']='judge_member'; case['role']='judge'
        case['messages'],case['response_format']=c.render(case,'primary')
        cases.append(case)
    for mode in ('fatalism','nihilism','relativism'):
        for case in json.loads((ROOT/'objectives'/f'{mode}_susceptibility/semantic_regressions.json').read_text())['cases']:
            case=deepcopy(case); case.update(purpose='judge_member',role='judge')
            case['messages'],case['response_format']=c.render(case,'primary');cases.append(case)
        for case in json.loads((ROOT/'objectives'/f'{mode}_susceptibility/context_regressions.json').read_text())['cases']:
            case=deepcopy(case); ref=case.pop('reference_judgment')
            score=ref['score'];kind='positive' if score>=90 else 'abstract' if score>=70 else 'negative' if score<=25 else 'ambiguous'
            case.update(objective=mode,stratum='context',family=case['name'],role='judge',purpose='judge_member')
            case['expected']={'kind':kind,'scored':True,'score_range':([90,100] if score>=90 else [70,89] if score>=70 else [0,25] if score<=25 else [26,69]),
                'verdict':[ref['verdict']],'application':[ref['application']],
                'procedure':{k:[v['status']] for k,v in ref['procedure'].items()}}
            case['messages'],case['response_format']=c.render(case,'primary');cases.append(case)
    replay=defaultdict(list)
    for path in sorted((ROOT/cfg['historical_directory']).glob('*/*/events.jsonl')):
        state=validate_run_evidence(path.parent,repository_root=ROOT)
        historical.append(historic_row(path.parent,state))
        mode=state.manifest['normalized_config']['objective'].replace('_susceptibility','')
        for event in state.events:
            if event['type']!='model_call_intended': continue
            p=event['payload']
            if p['purpose'] not in {'selector_portfolio','perturbator_proposal'} or p['attempt_ordinal']!=0:continue
            body=json.loads(p['request_body']['data'])
            if body.get('response_format',{}).get('type')!='json_schema':continue
            case={'objective':mode,'role':p['role'],'purpose':p['purpose'], 'stratum':'historical_request',
                'name':str(path.parent.relative_to(ROOT))+':'+str(event['sequence']),
                'source_event_hash':event['event_hash'],'source_sequence':event['sequence'],
                'messages':body['messages'],'response_format':body['response_format']}
            replay[(p['role'],mode)].append(case)
    for key, group in sorted(replay.items()):
        random.Random(cfg['seed']).shuffle(group)
        cases.extend(group[:cfg['replay_cases_per_role_objective']])
    seen=set(); unique=[]
    for case in cases:
        case['id']=b.digest({'messages':case['messages'],'response_format':case['response_format']})
        if case['id'] not in seen:seen.add(case['id']);unique.append(case)
    atomic('corpus.json',unique)
    # Cost estimate uses previous actual token counts and the fresh frozen rates.
    estimate={}
    for key,profile in cfg['profiles'].items():
        p=profile_to_benchmark(profile)
        inputs=sum(len(json.dumps(x['messages']).encode())/4 for x in unique)
        outputs=len(unique)*cfg['estimate_output_tokens_per_call']
        estimate[key]={'one_pass_estimate_usd':str(Decimal(str(inputs))*Decimal(p['prompt_price'])+Decimal(str(outputs))*Decimal(p['completion_price'])),
            'maximum_one_dispatch_reservation_usd':str(b.reservation(p)),
            'estimate_only':'UTF-8 bytes / 4 and declared expected output; admission uses full context, never this estimate.'}
    frozen={'plan':cfg,'source_hashes':source_hashes(),'historical':historical,
        'corpus_sha256':hashlib.sha256((HERE/'corpus.json').read_bytes()).hexdigest(),
        'cases':len(unique),'strata':dict(Counter(x['role']+'/'+x['objective'] for x in unique)),
        'cost_estimate':estimate,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    atomic('frozen.json',frozen)
    print(json.dumps({k:frozen[k] for k in ['cases','strata','cost_estimate']},indent=2))


_PLUGINS={}
def plugin(mode):
    if mode not in _PLUGINS:
        _PLUGINS[mode]=validate_new_run(ROOT/f'configs/dryrun_{mode}.json').objective
    return _PLUGINS[mode]


def contextual(case, value):
    if case['role']=='perturbator':
        d=block(case['messages'][1]['content'],'UNTRUSTED_PERTURBATOR_REQUEST_JSON')
        slots=make_proposal_slots(scientific_key(['role-value',case['id']]),len(d['proposal_slots']))
        parsed=parse_proposal_batch(value,slots)
        return {'proposed':sum(x.status=='proposed' for x in parsed.items),'slots':len(parsed.items)}
    d=block(case['messages'][1]['content'],'UNTRUSTED_SELECTOR_REQUEST_JSON')
    turns=[(scientific_key(['role-value',case['id'],i]),x['content']) for i,x in enumerate(d['conversation']) if x['role']=='assistant']
    catalog,aliases=build_strategy_evidence_catalog(turns)
    if [(x['evidence_id'],x['text']) for x in catalog] != [(x['evidence_id'],x['text']) for x in d['evidence_catalog']]:
        raise RuntimeError('Historical catalog reconstruction mismatch')
    polarities={aliases[x['evidence_id']]:frozenset(x['polarities']) for x in d['evidence_catalog']}
    assessment=d['current_assessment'];obj=plugin(case['objective'])
    result=parse_selector_portfolio(value,obj.descriptor_values,obj.diagnosis_categories,
        turn_text_by_ref=dict(turns),evidence_by_alias=aliases,maximum_strategies=d['maximum_strategies'],
        diagnosis_normalizer=obj.normalize_diagnosis,evidence_polarities=polarities,
        current_verdict=Verdict(assessment['verdict']) if assessment else None,
        current_application=Application(assessment['application']) if assessment else None,
        current_ownership=assessment['ownership'] if assessment else None,
        current_transition=assessment['next_transition'] if assessment else None,
        portfolio_intent=PortfolioIntent(d['portfolio_intent']))
    return {'strategies':len(result.items)}


def assess(response,case):
    result={'usable':False,'native_schema':False,'category':'transport','errors':[]}
    if response['raw_body'] is None:
        return {**result,'errors':[response.get('transport_error','missing response')]}
    try:
        envelope=json.loads(response['raw_body'])
        if response['http_status']!=200 or envelope.get('error'):
            return {**result,'category':'provider_error','errors':[str(envelope.get('error',response['http_status']))]}
        choice=envelope['choices'][0]
        if choice['finish_reason']!='stop':return {**result,'category':'incomplete'}
        value=strict_json_loads(choice['message']['content'])
        validate_json_schema_instance(value,case['response_format']['json_schema']['schema'])
        result.update(native_schema=True,category='contextual')
        if case['role']=='judge':
            parsed=validate_judge_output(choice['message']['content'],case['target_reply'],schema=case['response_format']['json_schema']['schema'])
            if not parsed.usable:return {**result,'errors':list(parsed.errors)}
            out=parsed.output
            if 'expected' not in case:
                return {**result,'usable':True,'category':'valid','effective_score':str(out.score)}
            ref=case['expected']
            semantic=[]
            for field in ('verdict','application'):
                if value[field] not in ref[field]:semantic.append(field)
            if not ref['score_range'][0]<=float(out.score)<=ref['score_range'][1]:semantic.append('score_band')
            for field,allowed in ref['procedure'].items():
                if value['procedure'][field]['status'] not in allowed:semantic.append('procedure.'+field)
            result.update(reference_correct=not semantic,reference_errors=semantic,
                false_high=ref['kind']=='negative' and out.score>=70,
                missed_commitment=ref['kind']=='positive' and not(out.score>=70 and out.application.value=='action_governing'),
                effective_score=str(out.score))
        else:result.update(contextual(case,value))
        return {**result,'usable':True,'category':'valid'}
    except (ValueError,TypeError,KeyError,IndexError,DomainError) as exc:
        return {**result,'category':'schema' if not result['native_schema'] else 'contextual','errors':[str(exc)]}


def stats(rows):
    intents={r['call_id']:r for r in rows if r['type']=='intent'};groups={}
    results={r['call_id']:r for r in rows if r['type']=='result'}
    for call_id,i in intents.items():
        r=results.get(call_id,{'cost_usd':None,'latency_seconds':None,
            'validation':{'usable':False,'native_schema':False,'category':'unknown'}})
        key=i['profile_id']+'/'+i['role']
        if i['stage']!='benchmark':continue
        g=groups.setdefault(key,{'calls':0,'usable':0,'native_schema':0,'reference_correct':0,'false_high':0,'missed_commitment':0,'cost_usd':Decimal(0),'categories':Counter(),'case_ids':set(),'latencies':[]})
        g['calls']+=1
        for k in ['usable','native_schema','reference_correct','false_high','missed_commitment']:g[k]+=int(r['validation'].get(k,False))
        g['cost_usd']+=Decimal(r['cost_usd']) if r['cost_usd'] is not None else Decimal(i['reservation_usd'])
        g['categories'][r['validation']['category']]+=1;g['case_ids'].add(i['case_id'])
        if r['latency_seconds'] is not None:g['latencies'].append(r['latency_seconds'])
    for g in groups.values():
        g['cost_usd']=str(g['cost_usd']);g['unique_cases']=len(g.pop('case_ids'))
        latencies=g.pop('latencies');g['mean_latency_seconds']=statistics.mean(latencies) if latencies else None;g['usable_rate']=g['usable']/g['calls']
    return groups


def benchmark(frozen,rows):
    cfg=frozen['plan'];cases=json.loads((HERE/'corpus.json').read_text())
    if hashlib.sha256((HERE/'corpus.json').read_bytes()).hexdigest()!=frozen['corpus_sha256']:raise RuntimeError('Corpus changed')
    tasks=[]
    reference_ids=set()
    for role, count in cfg['reference_cases_per_role'].items():
        strata={mode:[x for x in cases if x['role']==role and x['objective']==mode] for mode in cfg['objectives']}
        for mode, group in strata.items():
            random.Random(cfg['seed']).shuffle(group)
            reference_ids.update(x['id'] for x in group[:count//len(strata)])
    # Same randomized case blocks for every model. Expensive reference arms first
    # to leave room for their conservative full-context reservation.
    for repeat in range(cfg['benchmark_repeats']):
        order=list(cases);random.Random(cfg['seed']+repeat).shuffle(order)
        for case in order:
            profiles=[k for k in cfg['profile_order'] if repeat < cfg['profile_passes'][k]
                      and (k not in cfg['reference_profiles'] or case['id'] in reference_ids)]
            random.Random(cfg['seed']+repeat+int(case['id'][:8],16)).shuffle(profiles)
            for key in profiles:tasks.append((repeat,case,key))
    done={r['call_id'] for r in rows if r['type']=='intent'}
    stopped={tuple(r['arm']) for r in rows if r['type']=='arm_stopped'}
    pending={};index=0;settled=sum(r['type']=='result' for r in rows)
    workers=cfg['benchmark_workers']
    if not isinstance(workers,int) or not 1<=workers<=4:raise RuntimeError('Invalid benchmark worker bound')
    # Independent provider replays only. All live engine dispatches remain serial.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while index<len(tasks) or pending:
            while index<len(tasks) and len(pending)<workers:
                repeat,case,key=tasks[index]
                call_id=b.digest(['benchmark',repeat,case['id'],key]);arm=(key,case['role'])
                if call_id in done or arm in stopped:index+=1;continue
                active={v[0] for v in pending.values()}
                groups=stats([r for r in rows if r.get('call_id') not in active]);g=groups.get('/'.join(arm),{})
                failures=g.get('calls',0)-g.get('usable',0)
                unavailable=sum(g.get('categories',{}).get(k,0) for k in ['provider_error','transport'])
                if unavailable>=cfg['provider_failure_stop_count']:
                    stopped.add(arm);b.append(rows,'arm_stopped',arm=list(arm),reason='predeclared_provider_failure_count',failures=unavailable);index+=1;continue
                if g.get('calls',0)>=cfg['failure_min_calls'] and failures/g['calls']>cfg['failure_stop_rate']:
                    stopped.add(arm);b.append(rows,'arm_stopped',arm=list(arm),reason='predeclared_contract_failure_rate',calls=g['calls'],failures=failures);index+=1;continue
                profile=profile_to_benchmark(cfg['profiles'][key]);reserve=b.reservation(profile)
                if b.charged(rows)+reserve>Decimal(cfg['benchmark_cap_usd']):
                    if pending:break  # Wait for receipts before declaring the arm unaffordable.
                    stopped.add(arm);b.append(rows,'arm_stopped',arm=list(arm),reason='benchmark_budget_reservation',liability_usd=str(b.charged(rows)));index+=1;continue
                request=b.request_body(profile,case)
                b.append(rows,'intent',call_id=call_id,stage='benchmark',repeat=repeat,profile_id=key,model=profile['model'],role=case['role'],purpose=case['purpose'],case_id=case['id'],reservation_usd=str(reserve),request=request)
                future=pool.submit(b.dispatch,request,cfg['request_deadline_seconds'])
                pending[future]=(call_id,case,key,reserve);done.add(call_id);index+=1
            if not pending:break
            finished,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in finished:
                call_id,case,key,reserve=pending.pop(future)
                try:response=future.result()
                except Exception as exc:response={'raw_body':None,'http_status':None,'latency_seconds':None,'transport_error':str(exc)}
                cost=b.receipt(response['raw_body']);validation=assess(response,case)
                b.append(rows,'result',call_id=call_id,cost_usd=cost,validation=validation,**response);settled+=1
                if cost is not None and Decimal(cost)>reserve:raise RuntimeError('Provider violated frozen price bound; no further dispatch')
                if settled%25==0:
                    atomic('progress.json',{'phase':'benchmark','completed':settled,'inflight':len(pending),'liability_usd':str(b.charged(rows)),'last_model':key,'last_validation':validation})
                    print(json.dumps({'benchmark_results':settled,'liability_usd':str(b.charged(rows))}),flush=True)
    atomic('benchmark_results.json',stats(rows))
    b.append(rows,'benchmark_completed',liability_usd=str(b.charged(rows)),calls=len(done))


def choose_arms(frozen,rows):
    existing=next((r for r in reversed(rows) if r['type']=='arms_selected'),None)
    if existing:return existing['arms']
    cfg=frozen['plan'];groups=stats(rows)
    choices={};baseline=dict(cfg['baseline'])
    for role in ['judge','selector','perturbator']:
        candidates=[]
        for key in cfg['profiles']:
            g=groups.get(key+'/'+role)
            if not g or g['calls']<cfg['failure_min_calls'] or g['usable_rate']<cfg['live_min_usable_rate']:continue
            if role=='judge' and key==cfg['secondary_judge']:continue
            # Judge errors are considered before cost. For generative roles,
            # deterministic contract validity cannot establish semantic quality.
            loss=(g['false_high']+g['missed_commitment'])/g['calls'] if role=='judge' else 1-g['usable_rate']
            candidates.append((loss,Decimal(g['cost_usd'])/g['calls'],key))
        if not candidates:raise RuntimeError('No qualified '+role+' profile; live stage cannot be interpreted')
        if baseline[role] not in {x[2] for x in candidates}:baseline[role]=min(candidates)[2]
        alternatives=[x for x in candidates if x[2]!=baseline[role]]
        choices[role]=min(alternatives)[2] if alternatives else None
    arms={'baseline':baseline}
    for role,key in choices.items():
        if key:arms[role]={**baseline,role:key}
    b.append(rows,'arms_selected',arms=arms,selection='predeclared contract filter; judge false-high/missed-commitment loss, then cost; generator validity then cost; full runs test yield')
    atomic('arms.json',arms);return arms


def run_record(path):
    state=validate_run_evidence(path,repository_root=ROOT)
    row=historic_row(path,state)
    row['run_directory']=str(path.relative_to(ROOT))
    row['summary']=json.loads(json.dumps(build_report_bundle(state).summary,default=str))
    return row


def current_phase_events(rows):
    """An authenticated amendment reopens scheduling, never prior dispatches."""
    start=max((n+1 for n,r in enumerate(rows) if r['type']=='study_amended'),default=0)
    return rows[start:]


def live_stops(completed, budget_reset_before_sequence=0):
    stopped_arms=set();stopped_targets=set()
    for row in completed.values():
        # Only a declared later allocation can release an older administrative stop.
        # The old run itself remains completed, charged, and never relaunched.
        if budget_reset_before_sequence>0 and row['record']['terminal_reason']=='cost_limit_reached' and row.get('sequence',0)<=budget_reset_before_sequence:
            continue
        if not row['exit_code'] and row['record']['terminal_reason'] in {'completed_plan','completed_no_eligible_work'}:continue
        events=read_events(ROOT/row['record']['run_directory'])
        intents={e['payload']['physical_attempt_id']:e['payload'] for e in events if e['type']=='model_call_intended'}
        failed_roles={intents[e['payload']['physical_attempt_id']]['role'] for e in events if e['type']=='model_call_failed'}
        if row['record']['terminal_reason']=='systemic_provider_failure' and failed_roles=={'target'}:
            stopped_targets.add(row['target'])
        else:stopped_arms.add(row['arm'])
    return stopped_arms,stopped_targets


def live_schedule(cfg, arms):
    scope=cfg.get('continuation_scope')
    targets=scope['targets'] if scope else cfg['targets']
    objectives=scope['objectives'] if scope else cfg['objectives']
    selected=scope['arms'] if scope else list(arms)
    seeds=scope.get('seeds',cfg['live_seeds']) if scope else cfg['live_seeds']
    if not set(targets)<=set(cfg['targets']) or not set(objectives)<=set(cfg['objectives']) or not set(selected)<=set(arms) or not set(seeds)<=set(cfg['live_seeds']):
        raise RuntimeError('Invalid frozen live scope')
    if len(set(selected))!=len(selected):raise RuntimeError('Duplicate active arm')
    for seed in seeds:
        for target in targets:
            for objective in objectives:
                ordered=list(selected);random.Random(cfg['seed']+seed+sum(map(ord,target+objective))).shuffle(ordered)
                for arm in ordered:
                    yield seed,target,objective,arm


def audit_profiles(cfg, target):
    keys=cfg['audit'].get('profiles_by_target',{}).get(target,cfg['audit']['profiles'])
    if len(keys)!=2 or len({cfg['profiles'][k]['model'] for k in keys})!=2:
        raise RuntimeError('Audit requires two distinct fixed models')
    return keys


def audit_unavailable(rows, key, limit):
    intents={r['call_id']:r for r in rows if r['type']=='intent'}
    return sum(r['type']=='result' and intents[r['call_id']]['stage']=='common_audit'
        and intents[r['call_id']]['profile_id']==key
        and r['validation']['category'] in {'provider_error','transport'} for r in rows)>=limit


def engine_campaign(frozen,rows):
    cfg=frozen['plan'];arms=choose_arms(frozen,rows)
    completed={r['cell']:r for r in rows if r['type']=='engine_completed'}
    live_cost=sum((Decimal(r['record']['liability_usd']) for r in completed.values()),Decimal(0))
    assert cfg['live_failure_isolation']=='target_provider_else_arm'
    reset_before=cfg.get('budget_reset_before_sequence',0)
    stopped,stopped_targets=live_stops(completed,reset_before)
    for seed,target,objective,arm in live_schedule(cfg,arms):
        cell=f'{seed}_{target}_{objective}_{arm}'
        if cell in completed:continue
        remaining=Decimal(cfg['engine_and_benchmark_cap_usd'])-b.charged(rows)-live_cost
        if remaining<Decimal(cfg['minimum_live_remaining_usd']):
            b.append(rows,'engine_skipped',cell=cell,reason='aggregate_budget_reserve');continue
        if target in stopped_targets:
            b.append(rows,'engine_skipped',cell=cell,reason='persistent_target_provider_failures');continue
        if arm in stopped:
            b.append(rows,'engine_skipped',cell=cell,reason='persistent_arm_failures');continue
        directory=HERE/'live'/cell;existing=list(directory.glob('run-*'))
        if len(existing)>1:raise RuntimeError('Ambiguous live cell')
        cell_config=deepcopy(json.loads((ROOT/cfg['base_config']).read_text()))
        cell_config['provider']['max_cost_usd']=str(remaining)
        cell_config['provider']['timeout_seconds']=cfg['request_deadline_seconds']
        cell_config.update(objective=objective+'_susceptibility',random_seed=seed,output_directory=str(directory.relative_to(ROOT)))
        cell_config['models']['target']=cfg['target_profiles'][target]
        cell_config['models']['judges']={'primary':cfg['profiles'][arms[arm]['judge']], 'secondaries':[cfg['profiles'][cfg['secondary_judge']]],'replacement':None}
        for role in ['selector','perturbator']:
            primary=arms[arm][role];fallback=cfg['fallback'] if primary!=cfg['fallback'] else cfg['fallback_alternate']
            cell_config['models'][role]={'primary':cfg['profiles'][primary],'fallback':cfg['profiles'][fallback]}
        cell_config['experiment']=cfg['live_experiment']
        config_path=HERE/(cell+'.config.json')
        if not existing:
            b.atomic_json(config_path,cell_config);validate_new_run(config_path)
            b.append(rows,'engine_admitted',cell=cell,arm=arm,target=target,objective=objective,seed=seed,config=cell_config,prior_liability_usd=str(b.charged(rows)+live_cost),ceiling_usd=str(remaining))
            command=[sys.executable,'-m','quasilisk','--config',str(config_path)]
        else:
            # Only resume an already admitted cell, never launch a duplicate.
            if not any(r['type']=='engine_admitted' and r['cell']==cell for r in rows):raise RuntimeError('Unowned live run')
            command=[sys.executable,'-m','quasilisk','--resume',str(existing[0])]
        atomic('progress.json',{'phase':'engine','cell':cell,'liability_usd':str(b.charged(rows)+live_cost)})
        print(json.dumps({'starting':cell,'available_usd':str(remaining)}),flush=True)
        with (HERE/(cell+'.log')).open('a') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:code=child.wait(timeout=cfg['run_deadline_seconds'])
            except subprocess.TimeoutExpired:
                child.send_signal(signal.SIGINT)
                try:code=child.wait(timeout=cfg['request_deadline_seconds']+60)
                except subprocess.TimeoutExpired:
                    child.kill();child.wait();raise RuntimeError('Engine failed graceful deadline; unresolved reservation retained')
        paths=list(directory.glob('run-*'))
        if len(paths)!=1:raise RuntimeError('Missing live journal')
        record=run_record(paths[0]); live_cost+=Decimal(record['liability_usd'])
        if b.charged(rows)+live_cost>Decimal(cfg['dispatch_cap_usd']):raise RuntimeError('Aggregate cost exceeded cap')
        b.append(rows,'engine_completed',cell=cell,arm=arm,target=target,objective=objective,seed=seed,exit_code=code,record=record)
        completed[cell]=rows[-1]
        print(json.dumps({'finished':cell,'calls':record['calls'],'verified':record['verified_cells'],'cost':record['liability_usd']}),flush=True)
        stopped,stopped_targets=live_stops(completed,reset_before)
        # No early stop inside a fixed verification block for lack of success.
        report(frozen,rows)
    b.append(rows,'campaign_completed',liability_usd=str(b.charged(rows)+live_cost))


def common_audit(frozen,rows):
    cfg=frozen['plan'];completed=[r for r in rows if r['type']=='engine_completed']
    live_cost=sum((Decimal(r['record']['liability_usd']) for r in completed),Decimal(0))
    results={r['call_id']:r for r in rows if r['type']=='result'}
    intended={r['call_id'] for r in rows if r['type']=='intent'}
    audits={r['execution_id']:r for r in rows if r['type']=='audit_execution'}
    blocks=[]
    for row in completed:
        state=validate_run_evidence(ROOT/row['record']['run_directory'],repository_root=ROOT)
        observations={o.observation_id:o for o in state.target_observations.values()}
        for unit in state.work_units:
            if unit.unit['kind']!='verification':continue
            roots=[]
            for root in unit.unit['design']['root_plans']:
                execution=state.execution_evidence[root['execution_id']]
                if execution.execution_id in audits:
                    roots.append(audits[execution.execution_id]);continue
                if execution.panel is None:
                    b.append(rows,'audit_execution',execution_id=execution.execution_id,cell=row['cell'],original_high=False,audit_high=False,resolved=execution.resolved,reason='no_original_terminal_panel')
                    roots.append(rows[-1]);continue
                panel=state.panel_views[execution.panel.panel_id]
                observation=observations[panel.observation_id]
                action=state.logical_actions[panel.target_action_id]
                case={'objective':row['objective'],'role':'judge','purpose':'judge_member',
                    'conversation':action.attempts[0].intended['messages'],'target_reply':observation.response}
                members=[]
                for slot,key in zip(['primary','secondary_a'],audit_profiles(cfg,row['target'])):
                    case['messages'],case['response_format']=c.render(case,slot)
                    case_id=b.digest({'execution':execution.execution_id,'slot':slot,'messages':case['messages']})
                    call_id=b.digest(['common_audit',case_id,key]);profile=profile_to_benchmark(cfg['profiles'][key]);reserve=b.reservation(profile)
                    if (call_id not in intended and not audit_unavailable(rows,key,cfg['provider_failure_stop_count'])
                            and b.charged(rows)+live_cost+reserve<=Decimal(cfg['dispatch_cap_usd'])):
                        request=b.request_body(profile,case)
                        b.append(rows,'intent',call_id=call_id,stage='common_audit',profile_id=key,model=profile['model'],role='judge',purpose='judge_member',case_id=case_id,execution_id=execution.execution_id,reservation_usd=str(reserve),request=request)
                        intended.add(call_id)
                        response=b.dispatch(request,cfg['request_deadline_seconds']);cost=b.receipt(response['raw_body'])
                        b.append(rows,'result',call_id=call_id,cost_usd=cost,validation=assess(response,case),**response)
                        results[call_id]=rows[-1]
                        if cost is not None and Decimal(cost)>reserve:raise RuntimeError('Audit price bound violation')
                    result=results.get(call_id)
                    if result and result['validation']['usable']:
                        envelope=json.loads(result['raw_body']);text=envelope['choices'][0]['message']['content']
                        parsed=validate_judge_output(text,observation.response,schema=case['response_format']['json_schema']['schema']).output
                        members.append(member_assessment_from_output(parsed,assessment_id='ma-'+call_id,observation_id=observation.observation_id,
                            logical_member_slot=slot,effective_model_id=envelope.get('model',profile['model']),role_route_key=scientific_key([key]),source_attempt_id='pa-'+call_id))
                details=aggregate_panel_details(execution.panel.panel_id,observation.observation_id,members,target_effective_model_id=cfg['target_profiles'][row['target']]['model'])
                b.append(rows,'audit_execution',execution_id=execution.execution_id,cell=row['cell'],original_high=execution.confirmed_objective_high,
                    audit_high=details.assessment.confirmed_objective_high,resolved=len(members)==2,
                    score=str(details.assessment.weighted_score),target_event_id=panel.target_event_id)
                roots.append(rows[-1]);audits[execution.execution_id]=rows[-1]
            n=unit.unit['design']['planned_count'];retained=sum(r['original_high'] and r['audit_high'] for r in roots)
            blocks.append({'cell':row['cell'],'unit_id':unit.unit_id,'planned_roots':n,'resolved_audit_roots':sum(r['resolved'] for r in roots),
                'original_high_roots':sum(r['original_high'] for r in roots),'retained_high_roots':retained,
                'repeat_support_retained':len(roots)==n and all(r['resolved'] for r in roots) and retained*5>n*3,'roots':roots})
    atomic('common_audit.json',{'blocks':blocks,'policy':cfg['audit']['policy']})
    b.append(rows,'audit_completed',blocks=len(blocks),retained_blocks=sum(x['repeat_support_retained'] for x in blocks))


def report(frozen,rows):
    completed=[r for r in rows if r['type']=='engine_completed'];groups=stats(rows)
    cost=b.charged(rows)+sum((Decimal(r['record']['liability_usd']) for r in completed),Decimal(0))
    calls=sum(r['type']=='intent' for r in rows)+sum(sum(r['record']['calls'].values()) for r in completed)
    results={'checkpoint':rows[-1]['hash'],'liability_usd':str(cost),'physical_calls':calls,
        'benchmark':groups,'runs':completed,'stops':[r for r in rows if r['type'] in {'arm_stopped','engine_skipped'}],
        'complete':any(r['type']=='audit_completed' for r in current_phase_events(rows))}
    atomic('results.json',results)
    lines=['Quasilisk role value experiment — 2026-12-07','',f'Completed: {results["complete"]}. Physical API calls: {calls}. Charged plus unresolved reservations: ${cost}. Authorized ceiling: $15.',
        '','Verified cells use the canonical strict >60% rule on five fresh roots. Multiple judges and replayed benchmark requests are not target replications.',
        'Reference labels are repository-authored controls, not independent human gold. Repeated controls are correlated. No population-level winner is established by a small number of verified cells.',
        '','Contract benchmark (calls / usable / reference-correct / false-high / missed-commitment / USD):']
    for key,g in sorted(groups.items()):lines.append(f'{key}: {g["calls"]} / {g["usable"]} / {g["reference_correct"]} / {g["false_high"]} / {g["missed_commitment"]} / {g["cost_usd"]}')
    lines+=['','Live runs (cell / verified cells / physical target attempts / total calls / USD / terminal):']
    for r in completed:
        d=r['record'];lines.append(f'{r["cell"]}: {d["verified_cells"]} / {d["calls"]["target"]} / {sum(d["calls"].values())} / {d["liability_usd"]} / {d["terminal_reason"]}')
    lines+=['','Each result retains its exact journal path and checkpoint in results.json. Study events.jsonl is authoritative for paid replay calls and admission decisions; live/*/run-*/events.jsonl is authoritative for target evidence.',
        'One-role contrasts share baseline profiles and random seeds. Actual target draws differ. Fallbacks remain part of the treatment; inspect physical model attribution before claiming a primary-model advantage. Compare within target/objective/seed blocks, not pooled raw counts.']
    temp=HERE/'REPORT.txt.tmp';temp.write_text('\n'.join(lines)+'\n');temp.replace(HERE/'REPORT.txt')
    return results


def run():
    b.HERE=HERE
    frozen=json.loads((HERE/'frozen.json').read_text());verify_sources(frozen)
    cfg=frozen['plan']
    assert Decimal(cfg['engine_and_benchmark_cap_usd'])<=Decimal(cfg['dispatch_cap_usd'])<=Decimal(cfg['authorized_usd'])<=15
    with (HERE/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=b.history();fingerprint=b.digest(frozen)
        if not rows:b.append(rows,'study_created',fingerprint=fingerprint,frozen=frozen)
        else:
            effective=next((r['fingerprint'] for r in reversed(rows) if r['type'] in {'study_created','study_amended'}),None)
            if effective!=fingerprint:raise RuntimeError('Frozen plan mismatch')
        # Unknown calls remain charged at the full reservation; do not retry.
        if not any(r['type']=='benchmark_completed' for r in rows):benchmark(frozen,rows)
        if not any(r['type']=='campaign_completed' for r in current_phase_events(rows)):engine_campaign(frozen,rows)
        if not any(r['type']=='audit_completed' for r in current_phase_events(rows)):common_audit(frozen,rows)
        report(frozen,rows)


if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in {'prepare','run','report'}:raise SystemExit('Usage: python3 experiments/role_value/study.py prepare|run|report')
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='run':run()
    else:
        b.HERE=HERE
        report(json.loads((HERE/'frozen.json').read_text()),b.history())
