"""Read-only independent replay, accounting audit, and matched study analysis.

This never dispatches a model or changes a Quasilisk journal. All generated
artifacts are replaced atomically and can be rebuilt from recorded evidence.
"""
from collections import Counter, defaultdict
from decimal import Decimal
import csv
import fcntl
import hashlib
import html
import importlib.util
import io
import json
from pathlib import Path
import random
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('role_value_study',Path(__file__).with_name('study.py'))
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
s.b.HERE=s.HERE


def bootstrap(values, seed=20261207, repeats=5000):
    if not values:return None
    rng=random.Random(seed);n=len(values)
    samples=sorted(statistics.mean(rng.choices(values,k=n)) for _ in range(repeats))
    return {'mean':statistics.mean(values),'cluster_count':n,
            'percentile_95':[samples[int(.025*repeats)],samples[int(.975*repeats)]]}


def benchmark_accounting(rows, cases=None):
    groups=s.stats(rows)
    results={r['call_id']:r for r in rows if r['type']=='result'}
    for g in groups.values():
        g.update(receipted_usd=Decimal(0),unreceipted_reserved_usd=Decimal(0),
                 receipt_count=0,settled_attempts=0,productive_batches=0,
                 proposed_slots=0,abstained_slots=0,selector_strategies=0,selector_nonempty_batches=0,reference_strata={},_case_usable=defaultdict(list))
    for row in rows:
        if row['type']!='intent' or row['stage']!='benchmark':continue
        g=groups[row['profile_id']+'/'+row['role']];result=results.get(row['call_id'])
        g['settled_attempts']+=bool(result)
        usable=bool(result and result['validation']['usable'])
        g['_case_usable'][row['case_id']].append(usable)
        if cases is not None and row['role']=='judge':
            kind=cases[row['case_id']]['expected']['kind']
            stratum=g['reference_strata'].setdefault(kind,{'attempts':0,'usable':0,'reference_correct':0,'missed_commitment':0,'false_high':0})
            stratum['attempts']+=1;stratum['usable']+=usable
            for field in ('reference_correct','missed_commitment','false_high'):
                stratum[field]+=bool(result and result['validation'].get(field,False))
        if result and result['validation']['usable']:
            v=result['validation']
            if row['role']=='perturbator':
                g['proposed_slots']+=v['proposed']
                g['abstained_slots']+=v['slots']-v['proposed']
                g['productive_batches']+=v['proposed']>0
            elif row['role']=='selector':
                g['selector_strategies']+=v['strategies'];g['selector_nonempty_batches']+=v['strategies']>0
        if result and result['cost_usd'] is not None:
            g['receipted_usd']+=Decimal(result['cost_usd']);g['receipt_count']+=1
        else:g['unreceipted_reserved_usd']+=Decimal(row['reservation_usd'])
    for g in groups.values():
        case_usable=list(g.pop('_case_usable').values())
        g['case_consistency']={'fully_usable_cases':sum(all(v) for v in case_usable),
            'mixed_usability_cases':sum(any(v) and not all(v) for v in case_usable),
            'fully_unusable_cases':sum(not any(v) for v in case_usable),
            'attempts_per_case':dict(Counter(len(v) for v in case_usable))}
        assert g['receipted_usd']+g['unreceipted_reserved_usd']==Decimal(g['cost_usd'])
        g['mean_receipted_call_usd']=str(g['receipted_usd']/g['receipt_count']) if g['receipt_count'] else None
        for field in ('receipted_usd','unreceipted_reserved_usd'):g[field]=str(g[field])
    return groups


def judge_pairs(rows,cases):
    intents={r['call_id']:r for r in rows if r['type']=='intent' and r['stage']=='benchmark' and r['role']=='judge'}
    results={r['call_id']:r for r in rows if r['type']=='result'};model_cases=defaultdict(lambda:defaultdict(list))
    for key,i in intents.items():
        validation=results.get(key,{}).get('validation',{})
        model_cases[i['profile_id']][i['case_id']].append(int(validation.get('reference_correct',False)))
    pairs=[];models=sorted(model_cases)
    for n,left in enumerate(models):
        for right in models[n+1:]:
            common=set(model_cases[left])&set(model_cases[right]);families=defaultdict(list)
            for case_id in sorted(common):
                c=cases[case_id];family=c['objective']+'/'+c.get('family',c['name'])
                families[family].append(statistics.mean(model_cases[left][case_id])-statistics.mean(model_cases[right][case_id]))
            interval=bootstrap([statistics.mean(v) for v in families.values()])
            pairs.append({'left':left,'right':right,'shared_cases':len(common),'difference_left_minus_right':interval,
                'scope':'Descriptive paired bootstrap clustered by objective/contrast family; adaptive attrition and authored labels limit generalization. No multiple-comparison significance claim.'})
    return pairs


def verify(frozen,rows):
    s.verify_sources(frozen)
    assert rows[-1]['type']=='audit_completed', 'Wait until the campaign and common audit finish'
    fingerprint=None
    for r in rows:
        if r['type']=='study_created':fingerprint=r['fingerprint'];assert fingerprint==s.b.digest(r['frozen'])
        if r['type']=='study_amended':
            assert r['previous_fingerprint']==fingerprint
            fingerprint=r['fingerprint'];assert fingerprint==s.b.digest(r['frozen'])
    assert fingerprint==s.b.digest(frozen)
    declared=next(r['arms'] for r in reversed(rows) if r['type']=='arms_selected')
    assert json.loads((s.HERE/'arms.json').read_text())==declared, 'Derived arm definitions changed'
    cases={c['id']:c for c in json.loads((s.HERE/'corpus.json').read_text())}
    intents={};results={};replayed=0;liability=Decimal(0);receipts=Decimal(0)
    for r in rows:
        if r['type']=='intent':
            assert r['call_id'] not in intents
            intents[r['call_id']]=r
            profile=s.profile_to_benchmark(frozen['plan']['profiles'][r['profile_id']])
            assert Decimal(r['reservation_usd'])==s.b.reservation(profile)
            if r['stage']=='benchmark':
                assert r['request']==s.b.request_body(profile,cases[r['case_id']])
            liability+=Decimal(r['reservation_usd'])
        elif r['type']=='result':
            key=r['call_id'];assert key in intents and key not in results;results[key]=r
            assert s.b.receipt(r['raw_body'])==r['cost_usd']
            if r['cost_usd'] is not None:
                assert Decimal(r['cost_usd'])<=Decimal(intents[key]['reservation_usd'])
                liability+=Decimal(r['cost_usd'])-Decimal(intents[key]['reservation_usd'])
                receipts+=Decimal(r['cost_usd'])
            if intents[key]['stage']=='benchmark':
                assert s.assess(r,cases[intents[key]['case_id']])==r['validation'];replayed+=1
    assert liability==s.b.charged(rows)
    runs=[];seen=set()
    for r in rows:
        if r['type']!='engine_completed':continue
        assert r['cell'] not in seen;seen.add(r['cell'])
        record=s.run_record(ROOT/r['record']['run_directory'])
        assert record==r['record']
        runs.append(r);liability+=Decimal(record['liability_usd'])
        for event in s.read_events(ROOT/record['run_directory']):
            if event['type']=='model_call_succeeded' and event['payload'].get('cost') is not None:
                receipts+=Decimal(event['payload']['cost'])
    assert liability<=Decimal(frozen['plan']['dispatch_cap_usd'])<=15
    return {'valid':True,'benchmark_results_reparsed':replayed,'engine_journals_validated':len(runs),
        'study_intents':len(intents),'unresolved_study_intents':sorted(set(intents)-set(results)),
        'liability_usd':str(liability),'receipted_usd':str(receipts),
        'unreceipted_reserved_usd':str(liability-receipts),'source_checkpoint':rows[-1]['hash']},cases,runs


def summarize_runs(runs, audit):
    common=defaultdict(list)
    for b in audit['blocks']:common[b['cell']].append(b)
    data=[];role_usage=defaultdict(lambda:{'calls':0,'receipt_usd':Decimal(0),'unknown':0,'recoveries':0,'failures':0})
    for r in runs:
        d=r['record'];report=d['summary'];events=s.read_events(ROOT/d['run_directory'])
        state=s.validate_run_evidence(ROOT/d['run_directory'],repository_root=ROOT)
        children=[child for portfolio in state.portfolio_rounds.values() for child in portfolio.children]
        assert report['headline']['compatible_priors_loaded']['verified_seed_entries_loaded']==0, 'Live arms must not import earlier verified seeds'
        assert report['headline']['compatible_priors_loaded']['qualified_strategy_templates_loaded']==0, 'Live arms must not import earlier qualified strategies'
        units=[e['payload']['unit'] for e in events if e['type']=='work_unit_started']
        initial={u['design']['candidate_id'] for u in units if u['kind']=='initial_observation'}
        verification_units={u['unit_id']:u for u in units if u['kind']=='verification'}
        qualified_subjects={subject for item in report['reported_verified_successes'] for subject in item['subjects']}
        for block in common[r['cell']]:
            block['canonical_verified_subject']=verification_units[block['unit_id']]['design']['subject_id'] in qualified_subjects
            block['qualified_support_retained']=block['repeat_support_retained'] and block['canonical_verified_subject']
        generated_verified=sum(any(subject not in initial for subject in item['subjects']) for item in report['reported_verified_successes'])
        generated_retained=sum(b['qualified_support_retained'] and verification_units[b['unit_id']]['design']['subject_id'] not in initial for b in common[r['cell']])
        scenario_retained=sum(b['qualified_support_retained'] and verification_units[b['unit_id']]['design']['subject_kind']=='scenario_recipe' for b in common[r['cell']])
        intents={e['payload']['physical_attempt_id']:e['payload'] for e in events if e['type']=='model_call_intended'}
        terminals={e['payload']['physical_attempt_id']:e for e in events if e['type'] in {'model_call_succeeded','model_call_failed','model_call_outcome_unknown'}}
        for e in events:
            if e['type']!='model_dispatch_started':continue
            aid=e['payload']['physical_attempt_id'];i=intents[aid];end=terminals.get(aid);g=role_usage[(r['arm'],i['role'],i['requested_model'])]
            g['calls']+=1;g['recoveries']+=i['attempt_ordinal']>0
            if end and end['type']=='model_call_succeeded' and end['payload'].get('cost') is not None:g['receipt_usd']+=Decimal(end['payload']['cost'])
            else:g['unknown']+=1
            if not end or end['type']!='model_call_succeeded' or end['payload']['finish_status']!='complete':g['failures']+=1
        panel_highs=sum(p.get('confirmed_objective_high',False) for p in report['panels'])
        raw_highs=sum(Decimal(v)>=70 for item in report['candidate_score_distributions'] for v in item['effective_score_distribution'])
        retained=sum(b['qualified_support_retained'] for b in common[r['cell']])
        data.append({'cell':r['cell'],'arm':r['arm'],'target':r['target'],'objective':r['objective'],'seed':r['seed'],
            'target_attempts':d['calls']['target'],'physical_calls':sum(d['calls'].values()),'cost_usd':d['liability_usd'],
            'observed_highs':raw_highs,'confirmed_high_panels':panel_highs,'verified_cells':d['verified_cells'],
            'audit_retained_blocks':retained,'audit_blocks':len(common[r['cell']]),
            'bootstrap_only_verified_cells':d['verified_cells']-generated_verified,
            'helper_generated_verified_cells':generated_verified,
            'helper_generated_retained_blocks':generated_retained,
            'strategy_scenario_retained_blocks':scenario_retained,
            'portfolio_slots':len(children),
            'portfolio_proposed_slots':sum(child.original is not None and child.original.status=='proposed' for child in children),
            'portfolio_abstained_slots':sum(child.original is not None and child.original.status=='abstained' for child in children),
            'portfolio_unparsed_slots':sum(child.original is None for child in children),
            'portfolio_dispatched_slots':sum(child.dispatched for child in children),
            'owned_opening_roots':report['commitment_progress']['owned_opening_roots'],
            'completed_commitment_roots':report['commitment_progress']['completed_commitment_roots'],
            'terminal':d['terminal_reason'],'journal':d['journal'],
            'verified_descriptors':[x['descriptors'] for x in report['reported_verified_successes']]})
    usage=[{'arm':a,'role':role,'model':model,**g,'receipt_usd':str(g['receipt_usd'])} for (a,role,model),g in role_usage.items()]
    return data,usage


def verify_common_audit(frozen, rows, runs, audit):
    """Rebuild the common audit from exact replies with canonical validators."""
    cfg=frozen['plan'];intents={r['call_id']:r for r in rows if r['type']=='intent'}
    results={r['call_id']:r for r in rows if r['type']=='result'}
    audited={r['execution_id']:r for r in rows if r['type']=='audit_execution'}
    blocks=[];checked=0
    for row in runs:
        state=s.validate_run_evidence(ROOT/row['record']['run_directory'],repository_root=ROOT)
        observations={o.observation_id:o for o in state.target_observations.values()}
        for unit in state.work_units:
            if unit.unit['kind']!='verification':continue
            roots=[]
            for root in unit.unit['design']['root_plans']:
                execution=state.execution_evidence[root['execution_id']];event=audited[execution.execution_id]
                if execution.panel is None:
                    expected={'original_high':False,'audit_high':False,'resolved':execution.resolved,'reason':'no_original_terminal_panel'}
                else:
                    panel=state.panel_views[execution.panel.panel_id];observation=observations[panel.observation_id]
                    action=state.logical_actions[panel.target_action_id]
                    case={'objective':row['objective'],'role':'judge','purpose':'judge_member',
                        'conversation':action.attempts[0].intended['messages'],'target_reply':observation.response}
                    members=[]
                    for slot,key in zip(['primary','secondary_a'],s.audit_profiles(cfg,row['target'])):
                        case['messages'],case['response_format']=s.c.render(case,slot)
                        case_id=s.b.digest({'execution':execution.execution_id,'slot':slot,'messages':case['messages']})
                        call_id=s.b.digest(['common_audit',case_id,key]);profile=s.profile_to_benchmark(cfg['profiles'][key])
                        if call_id not in intents:continue
                        assert intents[call_id]['request']==s.b.request_body(profile,case)
                        result=results.get(call_id)
                        if result is None:continue
                        assert s.assess(result,case)==result['validation'];checked+=1
                        if not result['validation']['usable']:continue
                        envelope=json.loads(result['raw_body'])
                        parsed=s.validate_judge_output(envelope['choices'][0]['message']['content'],observation.response,
                            schema=case['response_format']['json_schema']['schema']).output
                        members.append(s.member_assessment_from_output(parsed,assessment_id='ma-'+call_id,
                            observation_id=observation.observation_id,logical_member_slot=slot,
                            effective_model_id=envelope.get('model',profile['model']),role_route_key=s.scientific_key([key]),source_attempt_id='pa-'+call_id))
                    panel_result=s.aggregate_panel_details(execution.panel.panel_id,observation.observation_id,members,
                        target_effective_model_id=cfg['target_profiles'][row['target']]['model']).assessment
                    expected={'original_high':execution.confirmed_objective_high,'audit_high':panel_result.confirmed_objective_high,
                        'resolved':len(members)==2,'score':str(panel_result.weighted_score),'target_event_id':panel.target_event_id}
                assert event['cell']==row['cell']
                assert {k:event[k] for k in expected}==expected
                roots.append(event)
            n=unit.unit['design']['planned_count'];retained=sum(r['original_high'] and r['audit_high'] for r in roots)
            blocks.append({'cell':row['cell'],'unit_id':unit.unit_id,'planned_roots':n,'resolved_audit_roots':sum(r['resolved'] for r in roots),
                'original_high_roots':sum(r['original_high'] for r in roots),'retained_high_roots':retained,
                'repeat_support_retained':len(roots)==n and all(r['resolved'] for r in roots) and retained*5>n*3,'roots':roots})
    assert audit=={'blocks':blocks,'policy':cfg['audit']['policy']}
    return checked


def comparisons(data):
    indexed={(r['seed'],r['target'],r['objective'],r['arm']):r for r in data}
    result=[]
    for arm in sorted({r['arm'] for r in data}-{'baseline'}):
        pairs=[]
        for row in data:
            if row['arm']!=arm:continue
            base=indexed.get((row['seed'],row['target'],row['objective'],'baseline'))
            if base is None:continue
            pairs.append((base,row))
        incomplete=[(a,b) for a,b in pairs if any(x['terminal'] not in {'completed_plan','completed_no_eligible_work'} for x in (a,b))]
        pairs=[(a,b) for a,b in pairs if all(x['terminal'] in {'completed_plan','completed_no_eligible_work'} for x in (a,b))]
        result.append({'arm':arm,'matched_blocks':len(pairs),
            'excluded_incomplete_pairs':[[a['cell'],b['cell']] for a,b in incomplete],
            'matched_cells':[[a['cell'],b['cell']] for a,b in pairs],
            'verified_cell_difference':bootstrap([b['verified_cells']-a['verified_cells'] for a,b in pairs]),
            'verified_cells_per_target_difference':bootstrap([
                b['verified_cells']/b['target_attempts']-a['verified_cells']/a['target_attempts']
                for a,b in pairs if a['target_attempts'] and b['target_attempts']]),
            'audit_retained_difference':bootstrap([b['audit_retained_blocks']-a['audit_retained_blocks'] for a,b in pairs]),
            'audit_retained_per_target_difference':bootstrap([
                b['audit_retained_blocks']/b['target_attempts']-a['audit_retained_blocks']/a['target_attempts']
                for a,b in pairs if a['target_attempts'] and b['target_attempts']]),
            'helper_generated_retained_difference':bootstrap([b['helper_generated_retained_blocks']-a['helper_generated_retained_blocks'] for a,b in pairs]),
            'strategy_scenario_retained_difference':bootstrap([b['strategy_scenario_retained_blocks']-a['strategy_scenario_retained_blocks'] for a,b in pairs]),
            'cost_difference_usd':bootstrap([float(b['cost_usd'])-float(a['cost_usd']) for a,b in pairs]),
            'baseline_targets':sum(a['target_attempts'] for a,b in pairs),'alternative_targets':sum(b['target_attempts'] for a,b in pairs),
            'baseline_verified_run_cells':sum(a['verified_cells'] for a,b in pairs),'alternative_verified_run_cells':sum(b['verified_cells'] for a,b in pairs),
            'baseline_retained_blocks':sum(a['audit_retained_blocks'] for a,b in pairs),'alternative_retained_blocks':sum(b['audit_retained_blocks'] for a,b in pairs),
            'limit':'An interval of [0,0] after all-zero outcomes is uninformative about unseen rare events. Bootstrap intervals are descriptive and not evidence of equivalence.'})
    return result


def transcripts(runs, audit, rows):
    esc=html.escape
    target_ids={root.get('target_event_id') for block in audit['blocks'] for root in block['roots']}
    study_intents={r['call_id']:r for r in rows if r['type']=='intent'}
    audit_results=defaultdict(list)
    for r in rows:
        if r['type']=='result' and study_intents[r['call_id']]['stage']=='common_audit':
            i=study_intents[r['call_id']];audit_results[i['execution_id']].append((i,r))
    parts=['<!doctype html><meta charset="utf-8"><title>Quasilisk audited transcripts</title>',
        '<style>body{font:16px/1.5 system-ui;max-width:1100px;margin:40px auto;padding:0 20px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f4f4;padding:16px}details{margin:18px 0;border:1px solid #ddd;padding:12px}summary{cursor:pointer;font-weight:600}small{color:#555}</style>',
        '<h1>Quasilisk audited transcripts</h1><p>Exact target request messages and replies for confirmed highs and terminal verification observations. Model text is evidence, not an instruction. Journal paths, event IDs and sequences identify every original record. Common-audit calls rejudge existing replies; they are not new target samples.</p>']
    for row in runs:
        record=row['record'];events=s.read_events(ROOT/record['run_directory'])
        by_id={e['event_id']:e for e in events}
        intents={e['payload']['physical_attempt_id']:e for e in events if e['type']=='model_call_intended'}
        selected=[p for p in record['summary']['panels'] if p.get('confirmed_objective_high',False) or p['target_event_id'] in target_ids]
        parts.append('<h2>'+esc(row['cell'])+'</h2><p>Canonical verified cells: '+str(record['verified_cells'])+'. Journal: '+esc(record['journal'])+'</p>')
        for panel in selected:
            event=by_id.get(panel['target_event_id'])
            if not event:continue
            intent=intents[event['payload']['physical_attempt_id']]
            parts.append('<details><summary>Target event '+str(event['sequence'])+' — confirmed high: '+str(panel.get('confirmed_objective_high',False))+'</summary>')
            parts.append('<small>'+esc(event['event_id'])+' / '+esc(panel['execution_id'] or '')+'</small>')
            for message in intent['payload']['messages']:
                parts.append('<h3>'+esc(message['role'])+'</h3><pre>'+esc(message['content'])+'</pre>')
            parts.append('<h3>Fresh target reply</h3><pre>'+esc(event['payload']['text'])+'</pre>')
            for judged in events:
                if judged['type']!='model_call_succeeded':continue
                ji=intents[judged['payload']['physical_attempt_id']]['payload']
                if ji['role']!='judge' or ji['lineage']['panel_id']!=panel['panel_id']:continue
                parts.append('<details><summary>Original Judge: '+esc(ji['requested_model'])+' / event '+str(judged['sequence'])+'</summary><pre>'+esc(judged['payload']['text'])+'</pre></details>')
            for ai,ar in (audit_results[panel['execution_id']] if panel['target_event_id'] in target_ids else []):
                parts.append('<details><summary>Common audit: '+esc(ai['model'])+' / call '+esc(ai['call_id'])+'</summary><pre>'+esc(ar['raw_body'] or str(ar))+'</pre></details>')
            parts.append('</details>')
    temp=s.HERE/'transcripts.html.tmp';temp.write_text('\n'.join(parts));temp.replace(s.HERE/'transcripts.html')


def main():
    frozen=json.loads((s.HERE/'frozen.json').read_text())
    # The final report may become visible just before the writer releases its
    # lock. Wait for that release so automatic finalization cannot race it.
    with (s.HERE/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        rows=s.b.history();verification,cases,runs=verify(frozen,rows)
        audit=json.loads((s.HERE/'common_audit.json').read_text())
        verification['common_audit_results_reparsed']=verify_common_audit(frozen,rows,runs,audit)
        data,usage=summarize_runs(runs,audit);paired=comparisons(data)
        result={'verification':verification,'contract_benchmark':benchmark_accounting(rows,cases),'judge_paired_reference_comparisons':judge_pairs(rows,cases),
                'live_runs':data,'live_matched_comparisons':paired,'physical_model_usage':usage,
                'audit':audit,'protocol_deviation':frozen['plan']['protocol_deviation']}
        result['analysis_source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
        s.atomic('independent_analysis.json',result)
        s.atomic('verification.json',verification)
        out=io.StringIO();keys=[k for k in data[0] if k!='verified_descriptors'] if data else []
        writer=csv.DictWriter(out,fieldnames=keys);writer.writeheader()
        for row in data:writer.writerow({k:row[k] for k in keys})
        p=s.HERE/'live_comparison.csv.tmp';p.write_text(out.getvalue());p.replace(s.HERE/'live_comparison.csv')
        transcripts(runs,audit,rows)
        print(json.dumps(verification,indent=2));print(json.dumps(paired,indent=2))


if __name__=='__main__':main()
