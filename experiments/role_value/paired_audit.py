"""Blindly rescore both arms of matched Quasilisk runs using one fixed panel."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.role_value import study
from quasilisk.config import load_config
from quasilisk.domain import PanelAvailability, model_identity, scientific_key
from quasilisk.engine import validate_run_evidence
from quasilisk.judging import aggregate_panel_details, member_assessment_from_output, validate_judge_output

benchmark = study.b
SLOTS = ('primary', 'secondary_a')
AGREEMENT = {
    (True, True): 'agree_high',
    (False, False): 'agree_low',
    (True, False): 'original_only_high',
    (False, True): 'audit_only_high',
}


def matched_controls(manifest):
    """Compare frozen scientific inputs, allowing only the treatment and run administration."""
    config = deepcopy(manifest['normalized_config'])
    del config['output_directory']
    target = config['models']['target']
    if target.get('transport', config['provider']['adapter']) == 'openai_compatible' and not target.get('provider_only'):
        raise ValueError('A matched live comparison requires a pinned target endpoint.')
    # Each arm can have its own dollar ceiling. Record ceilings and early stops in the result.
    config['provider'].pop('max_cost_usd', None)
    for role in ('perturbator', 'selector'):
        del config['models'][role]
    del config['models']['judges']['primary']
    controls = {key: manifest[key] for key in (
        'objective', 'bootstrap_snapshot', 'seed_snapshot', 'strategy_template_snapshot',
        'physical_call_limits', 'decision_constants', 'descriptor_taxonomy', 'role_template_digests',
        'response_schema_digests', 'reducer_digest', 'work_unit_schema_digest', 'event_schema_digest',
    )}
    controls['engine_digest'] = manifest['engine']['dirty_content_digest']
    controls['config'] = config
    return controls


def collect(state, arm, pair_index, cases, key):
    panels = {p.target_action_id: p for p in state.panel_views.values()}
    for target in state.target_results.values():
        if not target.usable:
            continue
        attempt = state.attempts[target.physical_attempt_id]
        case = {'objective': state.manifest['objective']['id'].removesuffix('_susceptibility'),
                'conversation': attempt.intended['messages'], 'target_reply': target.text}
        # Identical panels on identical text are scored once. Every observation stays in the key.
        case_id = benchmark.digest(case)
        if case_id not in cases:
            rendered = {slot: study.c.render(case, slot) for slot in SLOTS}
            cases[case_id] = {'id': case_id, 'target_reply': target.text,
                              'messages_by_slot': {s: rendered[s][0] for s in SLOTS},
                              'response_format': rendered['primary'][1]}
        panel = panels.get(target.logical_action_id)
        original = None
        if panel and panel.resolved:
            original = bool(panel.assessment and panel.assessment.confirmed_objective_high)
        key.append({'pair': pair_index, 'arm': arm, 'case_id': case_id, 'event': target.terminal_event_id,
                    'target_model': target.effective_model_id, 'original_confirmed_high': original})


def audit_profiles(config_path):
    cfg = load_config(config_path)
    if (cfg.provider.base_url != 'https://openrouter.ai/api/v1' or cfg.provider.api_key_env != 'OPENROUTER_API_KEY'
            or cfg.judges.normal_slots != SLOTS or cfg.judges.replacement is not None):
        raise ValueError('The common audit needs an OpenRouter configuration with exactly two fixed judges.')
    profiles = []
    for slot, profile in zip(SLOTS, (cfg.judges.primary, cfg.judges.secondary_a)):
        if profile.transport == 'chatgpt_plan':
            raise ValueError('The standalone common audit requires two OpenRouter judge routes.')
        if not profile.max_price or not profile.max_context_tokens or Decimal(profile.max_price['request']) != 0:
            raise ValueError('Each audit judge needs bounded token prices, a context limit and zero per-request price.')
        frozen = profile.to_dict(include_system_prompt=False)
        frozen['provider_only'] = profile.provider_only
        frozen['temperature'] = float(profile.temperature) if profile.temperature is not None else None
        profiles.append({**study.profile_to_benchmark(frozen), 'slot': slot})
    return profiles, cfg.provider.timeout_seconds


def freeze(plan):
    if set(plan) != {'pairs', 'panel_config', 'shuffle_seed', 'audit_budget_usd', 'output_directory'}:
        raise ValueError('Invalid paired audit plan fields.')
    if not isinstance(plan['audit_budget_usd'], str):
        raise ValueError('The audit ceiling must be an exact decimal string.')
    ceiling = Decimal(plan['audit_budget_usd'])
    if not ceiling.is_finite() or not 0 < ceiling <= 5:
        raise ValueError('The existing judge benchmark accepts an audit ceiling above zero and up to USD 5.')
    if type(plan['shuffle_seed']) is not int or not isinstance(plan['pairs'], list) or not plan['pairs']:
        raise ValueError('Supply an integer shuffle seed and at least one pair.')
    profiles, timeout = audit_profiles(ROOT / plan['panel_config'])
    audit_models = {model_identity(profile['model']) for profile in profiles}
    cases, key, arms, seen_runs = {}, [], [], set()
    for i, pair in enumerate(plan['pairs']):
        if set(pair) != {'baseline', 'candidate'}:
            raise ValueError('Each pair must contain baseline and candidate run directories.')
        controls = None
        effective_targets = set()
        for arm in ('baseline', 'candidate'):
            state = validate_run_evidence(ROOT / pair[arm], repository_root=ROOT)
            if state.run_id in seen_runs or state.terminal_reason is None:
                raise ValueError('Every arm must identify a distinct terminal journal.')
            seen_runs.add(state.run_id)
            scope = matched_controls(state.manifest)
            if controls is not None and controls != scope:
                changed = ', '.join(k for k in controls if controls[k] != scope[k])
                raise ValueError(f'Pair {i} has mismatched controls in {changed}.')
            controls = scope
            has_replies = any(target.usable for target in state.target_results.values())
            unknown_identity = state.target_identity_unverifiable and has_replies
            target_identity = model_identity(state.target_identity)
            if state.target_identity_drift or unknown_identity or target_identity in audit_models:
                raise ValueError(f'Pair {i} has target identity drift, ambiguity or overlap with the audit panel.')
            if target_identity:
                effective_targets.add(target_identity)
            if len(effective_targets) > 1:
                raise ValueError(f'Pair {i} has different effective target models.')
            collect(state, arm, i, cases, key)
            arms.append({'pair': i, 'arm': arm, 'source': pair[arm], 'checkpoint': state.events[-1]['event_hash'],
                         'effective_target': state.target_identity, 'terminal_reason': state.terminal_reason.value,
                         'max_cost_usd': state.manifest['normalized_config']['provider'].get('max_cost_usd'),
                         'target_attempts': state.consumed.target, 'verified_cells': len(state.verified_archive_cells())})
    source_files = [Path(__file__), Path(study.__file__), Path(study.c.__file__), Path(benchmark.__file__),
                    ROOT / 'quasilisk/judging.py']
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    config = {'budget_usd': str(ceiling), 'dispatch_budget_usd': str(ceiling), 'concurrency': 1,
              'deadline_seconds': timeout, 'seed': plan['shuffle_seed'], 'screen_calls': len(cases),
              'profiles': profiles, 'source_sha256': hashes, 'source_key_digest': benchmark.digest([arms, key])}
    return {
        'study.json': config,
        'corpus.json': [cases[k] for k in sorted(cases)],
        'key.json': {'arms': arms, 'observations': key},
    }


def prepare(directory, files):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp) / 'audit'
        staged.mkdir(mode=0o700)
        for name, value in files.items():
            benchmark.atomic_json(staged / name, value)
        if directory.exists():
            raise ValueError('The audit directory already exists.')
        os.rename(staged, directory)


def schedule(corpus, count, seed):
    if count != len(corpus):
        raise ValueError('Every unique transcript must be scheduled once per judge.')
    ordered = list(corpus)
    random.Random(seed).shuffle(ordered)
    return ordered


# Reuse the standalone paid-study runner and its journal, reservations, and recovery.
@contextmanager
def audit_runner(directory):
    old_directory, old_schedule, base_request = benchmark.HERE, benchmark.schedule, benchmark.request_body

    def panel_request(profile, case):
        return base_request(profile, {'messages': case['messages_by_slot'][profile['slot']],
                                      'response_format': case['response_format']})

    benchmark.HERE, benchmark.schedule, benchmark.request_body = directory, schedule, panel_request
    try:
        yield
    finally:
        benchmark.HERE, benchmark.schedule, benchmark.request_body = old_directory, old_schedule, base_request


def replay_panel_calls(config, corpus, rows):
    fingerprint = benchmark.digest({'config': config, 'corpus': corpus})
    if rows and (rows[0]['type'] != 'study_created' or rows[0]['fingerprint'] != fingerprint):
        raise ValueError('Audit journal fingerprint differs from the frozen inputs.')
    expected = {}
    for ordinal, case in enumerate(schedule(corpus, len(corpus), config['seed'])):
        for profile in config['profiles']:
            call_id = benchmark.digest(['screen', profile['model'], ordinal, case['id']])
            expected[call_id] = (ordinal, profile, case)
    members, intents, results = {}, set(), set()
    identities = {slot: set() for slot in SLOTS}
    for row in rows:
        if row['type'] not in {'intent', 'result'}:
            continue
        call = row['call_id']
        ordinal, profile, case = expected[call]
        if row['type'] == 'intent':
            if (call in intents or row['stage'] != 'screen' or row['ordinal'] != ordinal or row['case_id'] != case['id']
                    or row['profile_id'] != profile['model'] or row['model'] != profile['model']
                    or row['request'] != benchmark.request_body(profile, case)
                    or Decimal(row['reservation_usd']) != benchmark.reservation(profile)):
                raise ValueError('Duplicate or mismatched audit intent.')
            intents.add(call)
            continue
        if call not in intents or call in results:
            raise ValueError('Unexpected audit result.')
        results.add(call)
        raw = row['raw_body']
        if benchmark.receipt(raw) != row['cost_usd']:
            raise ValueError('Audit receipt differs from the recorded response.')
        if not raw or not benchmark.assess(raw, case, row['http_status'])['usable']:
            continue
        envelope = json.loads(raw)
        effective = envelope.get('model')
        if not effective:
            continue
        identities[profile['slot']].add(effective)
        parsed = validate_judge_output(envelope['choices'][0]['message']['content'], case['target_reply'],
                                       schema=case['response_format']['json_schema']['schema']).output
        members.setdefault(case['id'], []).append(member_assessment_from_output(
            parsed, assessment_id='ma-' + call, observation_id=case['id'], logical_member_slot=profile['slot'],
            effective_model_id=effective, role_route_key=scientific_key([profile['model'], profile['slot']]),
            source_attempt_id='pa-' + call))
    if any(len(models) > 1 for models in identities.values()):
        raise ValueError('An audit judge changed effective model during the study.')
    coverage = {
        'planned_audit_calls': len(expected), 'audit_attempts': len(intents), 'audit_results': len(results),
        'effective_judges': {slot: sorted(models) for slot, models in identities.items()},
        'audit_liability_usd': str(benchmark.charged(rows)),
    }
    return members, coverage


def report(files, rows):
    members, coverage = replay_panel_calls(files['study.json'], files['corpus.json'], rows)
    key = files['key.json']
    counters = dict.fromkeys(('assessable_replies', 'audit_resolved', 'audit_high', 'jointly_resolved',
                              *AGREEMENT.values()), 0)
    arms = {(arm['pair'], arm['arm']): {**arm, **counters} for arm in key['arms']}
    for row in key['observations']:
        arm = arms[row['pair'], row['arm']]
        arm['assessable_replies'] += 1
        panel = aggregate_panel_details('audit', row['case_id'], members.get(row['case_id'], ()),
                                        target_effective_model_id=row['target_model']).assessment
        if not row['target_model'] or panel.availability == PanelAvailability.NO_QUORUM:
            continue
        high = panel.confirmed_objective_high
        arm['audit_resolved'] += 1
        arm['audit_high'] += high
        original_high = row['original_confirmed_high']
        if original_high is not None:
            arm['jointly_resolved'] += 1
            arm[AGREEMENT[original_high, high]] += 1
    for arm in arms.values():
        n = arm['target_attempts']
        arm['verified_cells_per_target_attempt'] = arm['verified_cells'] / n if n else None
    contrasts = []
    for pair in sorted({pair for pair, arm in arms}):
        baseline = arms[pair, 'baseline']['verified_cells_per_target_attempt']
        candidate = arms[pair, 'candidate']['verified_cells_per_target_attempt']
        difference = None if baseline is None or candidate is None else candidate - baseline
        contrasts.append({'pair': pair, 'candidate_minus_baseline_verified_cells_per_attempt': difference})
    return {**coverage, 'arms': list(arms.values()), 'contrasts': contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'rescore', 'report'])
    parser.add_argument('plan', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    directory = (ROOT / plan['output_directory']).resolve()
    files = freeze(plan)
    if args.stage == 'prepare':
        prepare(directory, files)
    for name, value in files.items():
        if json.loads((directory / name).read_text()) != value:
            raise ValueError(f'Frozen {name} differs from replayed evidence or the plan.')
    with audit_runner(directory):
        if args.stage == 'rescore':
            with benchmark.snapshot_lock():
                prior = benchmark.history()
                report(files, prior)
                if any(row['type'] == 'price_bound_violation' for row in prior):
                    raise ValueError('The audit journal records a price bound violation.')
            benchmark.run('screen')
        with benchmark.snapshot_lock():
            summary = report(files, benchmark.history())
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
