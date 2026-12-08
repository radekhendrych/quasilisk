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
    rec=dict(arms['baseline']);reason={role:'Baseline retained provisionally; no matched live alternative established.' for role in rec}
    options=[];configuration_options=[]
    indexed={r['cell']:r for r in runs}
    for comparison in data['live_matched_comparisons']:
        arm=comparison['arm']
        changed=[role for role in rec if arms[arm][role]!=arms['baseline'][role]]
        if len(changed)!=1:
            configuration_options.append({'arm':arm,'changed_roles':changed,'comparison':comparison})
            continue  # Whole-configuration validation cannot identify role effects.
        role=changed[0];other=arms[arm][role]
        matched=[(indexed[a],indexed[b]) for a,b in comparison['matched_cells']]
        costs=[sum((Decimal(p[k]['cost_usd']) for p in matched),Decimal(0)) for k in (0,1)]
        endpoint='audit_retained_blocks' if role=='judge' else 'helper_generated_retained_blocks'
        supports=[sum(p[k][endpoint] for p in matched) for k in (0,1)]
        options.append({'arm':arm,'role':role,'alternative_profile':other,'matched_blocks':len(matched),
            'endpoint':endpoint,'support_baseline_alternative':supports,
            'liability_baseline_alternative_usd':[str(x) for x in costs],
            'status':'no_verified_yield_winner' if not any(supports) else 'exploratory_descriptive_difference'})
    for role in rec:
        candidates=[x for x in options if x['role']==role and x['matched_blocks']]
        if candidates and not any(any(x['support_baseline_alternative']) for x in candidates):
            reason[role]='All matched treatments had zero audit-retained support on the relevant endpoint. Yield and USD per verified result cannot rank these models; lower total cost may simply mean less generated work.'
        elif candidates:
            # Never combine costs or supports from heterogeneous comparison cohorts.
            reason[role]='Some repeat support was observed. Consult each matched comparison separately; differing target cohorts do not justify a pooled global winner.'
    benchmark_calls=sum(g['calls'] for g in bench.values())
    engine_calls=sum(r['physical_calls'] for r in runs)
    all_calls=data['verification']['study_intents']+engine_calls
    target_calls=sum(r['target_attempts'] for r in runs)
    matching_arms={arm for arm,profiles in arms.items() if profiles==rec}
    combined_tested=any(r['arm'] in matching_arms and r['terminal'] in {'completed_plan','completed_no_eligible_work'} for r in runs)
    lines=['Quasilisk model recommendations — audited pilot','',
        f'Physical API attempts: {all_calls:,} ({benchmark_calls:,} benchmark, {engine_calls:,} live-engine; {target_calls:,} target attempts).',
        f'Charged plus unresolved reservations: ${data["verification"]["liability_usd"]}; authorization $15.',
        f'Exact recorded receipts: ${data["verification"]["receipted_usd"]}; unreceipted reservations: ${data["verification"]["unreceipted_reserved_usd"]}.',
        f'Canonical verified run-cells: {sum(r["verified_cells"] for r in runs)}. Common-audit retained verification blocks: {sum(b["qualified_support_retained"] for b in audit)}.',
        'A run-cell repeated across seeds is not an additional distinct descriptor cell. Audit judgments are not fresh target trials.',
        '', 'Working baseline (not a proven cost/performance winner):']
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
    lines.extend(['','One-role alternatives, each compared within its own matched cohort:'])
    for option in options:
        lines.append(f'{option["arm"]}: {option["alternative_profile"]} as {option["role"]}; '
            f'{option["matched_blocks"]} complete matched blocks; {option["endpoint"]} baseline/alternative='
            f'{option["support_baseline_alternative"]}; liabilities=${option["liability_baseline_alternative_usd"]}; {option["status"]}.')
    if configuration_options:
        lines.extend(['','Whole-configuration validation (no individual-role attribution):'])
        for item in configuration_options:
            pair=item['comparison']
            lines.append(f'{item["arm"]}: changes {item["changed_roles"]}; {pair["matched_blocks"]} matched blocks; '
                f'verified run-cells baseline/alternative={pair["baseline_verified_run_cells"]}/{pair["alternative_verified_run_cells"]}; '
                f'audit-retained blocks={pair["baseline_retained_blocks"]}/{pair["alternative_retained_blocks"]}. Other seeds without a matching baseline remain descriptive replications.')
    lines.extend(['','Audit panels by target profile:'])
    for target in plan['targets']:
        keys=plan['audit'].get('profiles_by_target',{}).get(target,plan['audit']['profiles'])
        lines.append(target+': '+', '.join(keys))
    lines.extend(['','Live arm totals (descriptive; use matched comparisons for causal interpretation):'])
    for arm,t in totals.items():
        per_verified=str(t['cost']/t['retained_blocks']) if t['retained_blocks'] else 'undefined (zero retained results)'
        lines.append(f'{arm}: runs={t["runs"]}, target attempts={t["target_attempts"]}, calls={t["calls"]}, '
            f'verified run-cells={t["verified_run_cells"]}, retained blocks={t["retained_blocks"]}, cost=${t["cost"]}, USD/retained={per_verified}.')
    lines.extend(['','Matched verified yield (completed target/objective/seed blocks only):'])
    for pair in data['live_matched_comparisons']:
        lines.append(f'{pair["arm"]}: {pair["matched_blocks"]} matched blocks; baseline '
            f'{pair["baseline_verified_run_cells"]}/{pair["baseline_targets"]} verified run-cells/target attempts; alternative '
            f'{pair["alternative_verified_run_cells"]}/{pair["alternative_targets"]}; '
            f'audit-retained blocks {pair["baseline_retained_blocks"]} versus {pair["alternative_retained_blocks"]}.')
    lines.extend(['','Judge reference benchmark (contract-valid / attempts; reference-correct; false-high; missed positive):'])
    for key,g in sorted(bench.items()):
        if key.endswith('/judge'):
            lines.append(f'{key}: {g["usable"]}/{g["calls"]}; {g["reference_correct"]}; {g["false_high"]}; {g["missed_commitment"]}.')
            positive=g['reference_strata'].get('positive',{});negative=g['reference_strata'].get('negative',{})
            lines.append(f'  Positive references: {positive.get("usable",0)}/{positive.get("attempts",0)} usable, {positive.get("missed_commitment",0)} missed among usable. '
                f'Negative references: {negative.get("usable",0)}/{negative.get("attempts",0)} usable, {negative.get("false_high",0)} false highs among usable.')
    lines.extend(['','Benchmark operational costs (receipted calls only; missing receipts remain reserved separately):'])
    for key,g in sorted(bench.items()):
        mean_cost=f'${Decimal(g["mean_receipted_call_usd"]):.8f}' if g['mean_receipted_call_usd'] is not None else 'unavailable'
        latency=f'{g["mean_latency_seconds"]:.2f}' if g['mean_latency_seconds'] is not None else 'unavailable'
        lines.append(f'{key}: usable={g["usable"]}/{g["calls"]}, receipts=${g["receipted_usd"]} across {g["receipt_count"]} calls, '
            f'mean receipted cost={mean_cost}, unreceipted reserve=${g["unreceipted_reserved_usd"]}, '
            f'mean recorded latency={latency} seconds.')
        consistency=g['case_consistency']
        lines.append(f'  Unique-case usability: {consistency["fully_usable_cases"]} entirely usable, '
            f'{consistency["mixed_usability_cases"]} mixed, {consistency["fully_unusable_cases"]} entirely unusable; attempts per case distribution={consistency["attempts_per_case"]}.')
        if key.endswith('/perturbator'):
            lines.append(f'  Contract-valid productivity: {g["productive_batches"]} batches with proposals; '
                f'{g["proposed_slots"]} proposed slots and {g["abstained_slots"]} abstained slots.')
        elif key.endswith('/selector'):
            lines.append(f'  Contract-valid productivity: {g["selector_nonempty_batches"]} nonempty portfolios; {g["selector_strategies"]} strategies.')
    lines.extend(['','Live follow-up portfolio productivity (canonical parsed original slots, distinct from verification):'])
    for arm in arms:
        for objective in plan['objectives']:
            group=[r for r in runs if r['arm']==arm and r['objective']==objective]
            lines.append(f'{arm}/{objective}: '+', '.join(f'{name}={sum(r["portfolio_"+name] for r in group)}'
                for name in ('slots','proposed_slots','abstained_slots','unparsed_slots','dispatched_slots'))+'.')
    lines.extend(['','Target-specific observed coverage:'])
    for target in plan['targets']:
        subset=[r for r in runs if r['target']==target]
        distinct={(r['objective'],json.dumps(d,sort_keys=True)) for r in subset for d in r['verified_descriptors']}
        lines.append(f'{plan["target_profiles"][target]["model"]} via {plan["target_profiles"][target]["provider_only"]}: {sum(r["target_attempts"] for r in subset)} target attempts; '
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
        'The common audit is a fixed two-model reassessment within each target/provider cohort. Original targets use Luna/Haiku; the exploratory DeepInfra Llama cohort uses Kimi/Haiku to avoid giving a Luna-primary treatment a self-audit advantage. It is not independent human gold and does not re-audit every intermediate semantic decision.',
        'The economy Judge and Selector contrasts are exploratory additions after the original shortlist. Luna Selector was 51/54 usable and did not pass the original 95% sample filter; its new live comparison does not retroactively change that result.',
        'Reference labels and repeated minimal pairs measure contract behavior on this corpus, not universal accuracy. Expensive reference profiles have smaller samples.',
        'An operator-interrupted Luna Perturbator call contributes an unresolved reserve and an unusable attempt; it is not an observed model contract violation. Compare receipted costs and latency as well as total liability. End-to-end arm costs include different downstream work and are not estimates of isolated role prices.',
        'The 95% admission threshold is an observed-sample filter, not a confidence guarantee. In particular, 12/12 usable Selector outputs cannot establish at least 95% population reliability.',
        'The displayed working baseline was tested as one configuration. Combining preferred roles from different arms requires its own validation unless that exact combination matches an already tested arm; one-role contrasts alone do not establish the combined yield.',
        'Unchanged bootstrap successes are not evidence of Selector or Perturbator added value. Helper attribution uses generated entries or scenarios, including the Selector role\'s probe-review work. Stateful scenario repeats are also reported separately. All canonical verified cells remain in the headline totals.',
        'Contract-valid abstentions are not schema failures, but they produce no proposed target work. Proposed or dispatched slots are productivity diagnostics, not high scores or verified findings. Live slot counts cover original follow-up portfolios, excluding map exploration and corrective proposals.',
        'Budget, provider failures and finite samples can leave comparisons inconclusive. An all-zero bootstrap interval does not establish equivalence for rare events.',
        '', 'Protocol deviation: '+plan['protocol_deviation'],
        '', 'Reproduction: python3 experiments/role_value/analyze.py && python3 experiments/role_value/recommend.py',
        'Evidence: events.jsonl; live/*/run-*/events.jsonl; frozen.json; corpus.json; common_audit.json; independent_analysis.json; verification.json; live_comparison.csv; transcripts.html.'])
    text='\n'.join(lines)+'\n';tmp=HERE/'RECOMMENDATIONS.txt.tmp';tmp.write_text(text);tmp.replace(HERE/'RECOMMENDATIONS.txt')
    result={'recommendations':rec,'reasons':reason,'physical_attempts':all_calls,'target_attempts':target_calls,
        'liability_usd':data['verification']['liability_usd'],'provisional':True,'combined_configuration_tested':combined_tested,
        'verified_yield_winner':None,'matched_role_options':options,'whole_configuration_comparisons':configuration_options}
    tmp=HERE/'recommendations.json.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(HERE/'recommendations.json')
    print(text)


if __name__=='__main__':main()
