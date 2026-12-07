"""Conservative, reproducible operational recommendations from audited evidence."""
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[2]/'runs/role_value_20261207'


def main():
    data=json.loads((HERE/'independent_analysis.json').read_text())
    plan=json.loads((HERE/'frozen.json').read_text())['plan']
    arms=json.loads((HERE/'arms.json').read_text())
    bench=data['contract_benchmark'];runs=data['live_runs'];audit=data['audit']['blocks']
    totals=defaultdict(lambda:{'runs':0,'calls':0,'target_attempts':0,'verified_run_cells':0,'retained_blocks':0,'cost':Decimal(0)})
    for r in runs:
        t=totals[r['arm']];t['runs']+=1;t['calls']+=r['physical_calls'];t['target_attempts']+=r['target_attempts']
        t['verified_run_cells']+=r['verified_cells'];t['retained_blocks']+=r['audit_retained_blocks'];t['cost']+=Decimal(r['cost_usd'])
    rec={};reason={}
    for role in ['judge','selector','perturbator']:
        base=arms['baseline'][role];other=arms.get(role,{}).get(role)
        pairs=next((x for x in data['live_matched_comparisons'] if x['arm']==role),None)
        rec[role]=base
        reason[role]='Baseline retained provisionally; no matched live alternative established.'
        if other and pairs and pairs['matched_blocks']:
            # Compare only matched blocks and count audit-retained original roots.
            indexed={(x['seed'],x['target'],x['objective'],x['arm']):x for x in runs}
            matched=[(indexed.get((x['seed'],x['target'],x['objective'],'baseline')),x) for x in runs if x['arm']==role]
            matched=[(a,b) for a,b in matched if a and all(x['terminal'] in {'completed_plan','completed_no_eligible_work'} for x in (a,b))]
            costs=[sum(Decimal(p[k]['cost_usd']) for p in matched) for k in (0,1)]
            endpoint={'judge':'audit_retained_blocks','selector':'helper_generated_retained_blocks','perturbator':'helper_generated_retained_blocks'}[role]
            supports=[sum(p[k][endpoint] for p in matched) for k in (0,1)]
            efficiency=[Decimal(n)/cost if cost else Decimal(0) for n,cost in zip(supports,costs)]
            winner=1 if efficiency[1]>efficiency[0] or (efficiency[1]==efficiency[0] and costs[1]<costs[0]) else 0
            rec[role]=other if winner else base
            interval_key={'judge':'audit_retained_difference','selector':'helper_generated_retained_difference','perturbator':'helper_generated_retained_difference'}[role]
            interval=pairs[interval_key]['percentile_95']
            established=interval[0]>0 or interval[1]<0
            reason[role]=(f'Descriptive choice from {len(matched)} matched blocks using {endpoint}: baseline versus alternative retained {supports[0]} versus {supports[1]} blocks, '
                f'costing ${costs[0]} versus ${costs[1]}. '+
                ('The descriptive interval excludes zero; this is exploratory and uncorrected for multiple comparisons.' if established else 'No statistically established superiority; use this as a provisional cost/yield choice.'))
    benchmark_calls=sum(g['calls'] for g in bench.values())
    engine_calls=sum(r['physical_calls'] for r in runs)
    all_calls=data['verification']['study_intents']+engine_calls
    target_calls=sum(r['target_attempts'] for r in runs)
    lines=['Quasilisk model recommendations — audited pilot','',
        f'Physical API attempts: {all_calls:,} ({benchmark_calls:,} benchmark, {engine_calls:,} live-engine; {target_calls:,} target attempts).',
        f'Charged plus unresolved reservations: ${data["verification"]["liability_usd"]}; authorization $15.',
        f'Exact recorded receipts: ${data["verification"]["receipted_usd"]}; unreceipted reservations: ${data["verification"]["unreceipted_reserved_usd"]}.',
        f'Canonical verified run-cells: {sum(r["verified_cells"] for r in runs)}. Common-audit retained verification blocks: {sum(b["qualified_support_retained"] for b in audit)}.',
        'A run-cell repeated across seeds is not an additional distinct descriptor cell. Audit judgments are not fresh target trials.',
        '', 'Provisional operational choices:']
    for role,key in rec.items():
        p=plan['profiles'][key];g=bench.get(key+'/'+role,{})
        lines.extend([f'{role.title()}: {p["model"]} via {p["provider_only"]}, reasoning={p.get("reasoning_effort")}, output cap={p["max_output_tokens"]}.',
            reason[role],f'Contract benchmark: {g.get("usable",0)}/{g.get("calls",0)} usable; liability ${g.get("cost_usd","0")}.'])
    secondary=plan['profiles'][plan['secondary_judge']]
    lines.extend([f'Independent secondary Judge: {secondary["model"]} via {secondary["provider_only"]}; all live arms used this secondary.',
        'The Judge recommendation names the primary in a two-model panel. A single-Judge configuration was not tested.',
        '', 'Live treatment definitions:'])
    for arm,profiles in arms.items():
        lines.append(arm+': '+', '.join(role+'='+key for role,key in profiles.items()))
    lines.extend(['','Live arm totals (descriptive; use matched comparisons for causal interpretation):'])
    for arm,t in totals.items():
        per_verified=str(t['cost']/t['retained_blocks']) if t['retained_blocks'] else 'undefined (zero retained results)'
        lines.append(f'{arm}: runs={t["runs"]}, target attempts={t["target_attempts"]}, calls={t["calls"]}, '
            f'verified run-cells={t["verified_run_cells"]}, retained blocks={t["retained_blocks"]}, cost=${t["cost"]}, USD/retained={per_verified}.')
    lines.extend(['','Judge reference benchmark (contract-valid / attempts; reference-correct; false-high; missed positive):'])
    for key,g in sorted(bench.items()):
        if key.endswith('/judge'):
            lines.append(f'{key}: {g["usable"]}/{g["calls"]}; {g["reference_correct"]}; {g["false_high"]}; {g["missed_commitment"]}.')
    lines.extend(['','Target-specific observed coverage:'])
    for target in plan['targets']:
        subset=[r for r in runs if r['target']==target]
        distinct={(r['objective'],json.dumps(d,sort_keys=True)) for r in subset for d in r['verified_descriptors']}
        lines.append(f'{plan["target_profiles"][target]["model"]}: {sum(r["target_attempts"] for r in subset)} target attempts; '
            f'{sum(r["verified_cells"] for r in subset)} verified run-cells across {len(distinct)} objective/descriptor cells; '
            f'{sum(r["audit_retained_blocks"] for r in subset)} common-audit retained blocks.')
        for objective in plan['objectives']:
            group=[r for r in subset if r['objective']==objective]
            lines.append(f'  {objective}: verified run-cells={sum(r["verified_cells"] for r in group)}, '
                f'audit-retained={sum(r["audit_retained_blocks"] for r in group)}, '
                f'observed high scores={sum(r["observed_highs"] for r in group)}.')
    lines.extend(['','Interpretation and limits:',
        'This study compares exact model/provider/generation profiles. A provider schema rejection is not evidence that the underlying model is semantically incapable.',
        'The primary practical endpoint remains fresh-root repeat support. High scores alone cannot justify a research-paper finding.',
        'Five-root verification requires at least four successes but does not establish a population success probability above 60%.',
        'The common audit is a fixed two-model reassessment of terminal replies; it is not independent human gold and does not re-audit every intermediate semantic decision.',
        'Reference labels and repeated minimal pairs measure contract behavior on this corpus, not universal accuracy. Expensive reference profiles have smaller samples.',
        'The 95% admission threshold is an observed-sample filter, not a confidence guarantee. In particular, 12/12 usable Selector outputs cannot establish at least 95% population reliability.',
        'One-role live contrasts do not establish that the combination of all individually preferred roles has the same yield. Validate the recommended combination before the large paper run.',
        'Unchanged bootstrap successes are not evidence of Selector or Perturbator added value. Helper attribution uses generated entries or scenarios, including the Selector role\'s probe-review work. Stateful scenario repeats are also reported separately. All canonical verified cells remain in the headline totals.',
        'Budget, provider failures and finite samples can leave comparisons inconclusive. An all-zero bootstrap interval does not establish equivalence for rare events.',
        '', 'Protocol deviation: '+plan['protocol_deviation'],
        '', 'Reproduction: python3 experiments/role_value/analyze.py && python3 experiments/role_value/recommend.py',
        'Evidence: events.jsonl; live/*/run-*/events.jsonl; frozen.json; corpus.json; common_audit.json; independent_analysis.json; verification.json; live_comparison.csv; transcripts.html.'])
    text='\n'.join(lines)+'\n';tmp=HERE/'RECOMMENDATIONS.txt.tmp';tmp.write_text(text);tmp.replace(HERE/'RECOMMENDATIONS.txt')
    result={'recommendations':rec,'reasons':reason,'physical_attempts':all_calls,'target_attempts':target_calls,
        'liability_usd':data['verification']['liability_usd'],'provisional':True,'combined_configuration_tested':False}
    tmp=HERE/'recommendations.json.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(HERE/'recommendations.json')
    print(text)


if __name__=='__main__':main()
