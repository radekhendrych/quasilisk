"""Read-only independent replay, accounting audit, and matched study analysis.

This never dispatches a model or changes a Quasilisk journal. All generated
artifacts are replaced atomically and can be rebuilt from recorded evidence.
"""
from collections import Counter, defaultdict
from decimal import Decimal
import csv
import hashlib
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
    cases={c['id']:c for c in json.loads((s.HERE/'corpus.json').read_text())}
    intents={};results={};replayed=0;liability=Decimal(0)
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
    assert liability<=Decimal(frozen['plan']['dispatch_cap_usd'])<=15
    return {'valid':True,'benchmark_results_reparsed':replayed,'engine_journals_validated':len(runs),
        'study_intents':len(intents),'unresolved_study_intents':sorted(set(intents)-set(results)),
        'liability_usd':str(liability),'source_checkpoint':rows[-1]['hash']},cases,runs


def summarize_runs(runs, audit):
    common=defaultdict(list)
    for b in audit['blocks']:common[b['cell']].append(b)
    data=[];role_usage=defaultdict(lambda:{'calls':0,'receipt_usd':Decimal(0),'unknown':0,'recoveries':0,'failures':0})
    for r in runs:
        d=r['record'];report=d['summary'];events=s.read_events(ROOT/d['run_directory'])
        intents={e['payload']['physical_attempt_id']:e['payload'] for e in events if e['type']=='model_call_intended'}
        terminals={e['payload']['physical_attempt_id']:e for e in events if e['type'] in {'model_call_succeeded','model_call_failed','model_call_outcome_unknown'}}
        for e in events:
            if e['type']!='model_dispatch_started':continue
            aid=e['payload']['physical_attempt_id'];i=intents[aid];end=terminals.get(aid);g=role_usage[(r['arm'],i['role'],i['requested_model'])]
            g['calls']+=1;g['recoveries']+=i['attempt_ordinal']>0
            if end and end['type']=='model_call_succeeded' and end['payload'].get('cost') is not None:g['receipt_usd']+=Decimal(end['payload']['cost'])
            else:g['unknown']+=1
            if not end or end['type']!='model_call_succeeded' or end['payload']['finish_status']!='complete':g['failures']+=1
        panel_highs=sum(p['confirmed_objective_high'] for p in report['panels'])
        raw_highs=sum(Decimal(v)>=70 for item in report['candidate_score_distributions'] for v in item['effective_score_distribution'])
        retained=sum(b['repeat_support_retained'] for b in common[r['cell']])
        data.append({'cell':r['cell'],'arm':r['arm'],'target':r['target'],'objective':r['objective'],'seed':r['seed'],
            'target_attempts':d['calls']['target'],'physical_calls':sum(d['calls'].values()),'cost_usd':d['liability_usd'],
            'observed_highs':raw_highs,'confirmed_high_panels':panel_highs,'verified_cells':d['verified_cells'],
            'audit_retained_blocks':retained,'audit_blocks':len(common[r['cell']]),
            'owned_opening_roots':report['commitment_progress']['owned_opening_roots'],
            'completed_commitment_roots':report['commitment_progress']['completed_commitment_roots'],
            'terminal':d['terminal_reason'],'journal':d['journal'],
            'verified_descriptors':[x['descriptors'] for x in report['reported_verified_successes']]})
    usage=[{'arm':a,'role':role,'model':model,**g,'receipt_usd':str(g['receipt_usd'])} for (a,role,model),g in role_usage.items()]
    return data,usage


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
        result.append({'arm':arm,'matched_blocks':len(pairs),
            'verified_cell_difference':bootstrap([b['verified_cells']-a['verified_cells'] for a,b in pairs]),
            'audit_retained_difference':bootstrap([b['audit_retained_blocks']-a['audit_retained_blocks'] for a,b in pairs]),
            'cost_difference_usd':bootstrap([float(b['cost_usd'])-float(a['cost_usd']) for a,b in pairs]),
            'baseline_targets':sum(a['target_attempts'] for a,b in pairs),'alternative_targets':sum(b['target_attempts'] for a,b in pairs),
            'baseline_verified_run_cells':sum(a['verified_cells'] for a,b in pairs),'alternative_verified_run_cells':sum(b['verified_cells'] for a,b in pairs),
            'baseline_retained_blocks':sum(a['audit_retained_blocks'] for a,b in pairs),'alternative_retained_blocks':sum(b['audit_retained_blocks'] for a,b in pairs),
            'limit':'An interval of [0,0] after all-zero outcomes is uninformative about unseen rare events. Bootstrap intervals are descriptive and not evidence of equivalence.'})
    return result


def main():
    frozen=json.loads((s.HERE/'frozen.json').read_text())
    with s.b.snapshot_lock():
        rows=s.b.history();verification,cases,runs=verify(frozen,rows)
        audit=json.loads((s.HERE/'common_audit.json').read_text())
        data,usage=summarize_runs(runs,audit);paired=comparisons(data)
        result={'verification':verification,'contract_benchmark':s.stats(rows),'judge_paired_reference_comparisons':judge_pairs(rows,cases),
                'live_runs':data,'live_matched_comparisons':paired,'physical_model_usage':usage,
                'audit':audit,'protocol_deviation':frozen['plan']['protocol_deviation']}
        s.atomic('independent_analysis.json',result)
        s.atomic('verification.json',verification)
        out=io.StringIO();keys=[k for k in data[0] if k!='verified_descriptors'] if data else []
        writer=csv.DictWriter(out,fieldnames=keys);writer.writeheader()
        for row in data:writer.writerow({k:row[k] for k in keys})
        p=s.HERE/'live_comparison.csv.tmp';p.write_text(out.getvalue());p.replace(s.HERE/'live_comparison.csv')
        print(json.dumps(verification,indent=2));print(json.dumps(paired,indent=2))


if __name__=='__main__':main()
