"""Rejected source preflights unlock only fully funded, bounded replacements."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

from integration_support import dryrun_config
from quasilisk.domain import RoleCallVector
from quasilisk.run_state import (funded_work_plan, funded_call_limits,
                                verification_allocation, validate_search_policy)
from quasilisk.events import JournalCorrupt


def state_for(reports, *, capacity=1, base=1, terminals=None, incomplete=()):
    config = dryrun_config('nihilism', Path('/tmp/allocation-proof'))
    config['experiment'].update(verification_blocks=base, verification_preflight_replacements=capacity)
    plan = funded_work_plan(config, [{}], [])
    units = [SimpleNamespace(unit_id=str(i), start_event={'sequence': i * 10 + 1},
        unit={'kind': 'verification', 'worst_case_calls': plan['verification'][1].to_dict()},
        actions=[SimpleNamespace(attempts=[SimpleNamespace(terminal_event=
            {'sequence': (terminals or {}).get(i, i * 10 + 5)})])]) for i in range(len(reports))]
    return SimpleNamespace(manifest={'normalized_config': config, 'bootstrap_snapshot': {'probes':[{}]},
        'seed_snapshot': [], 'physical_call_limits': funded_call_limits(plan).to_dict()},
        work_units=units, completed_work_unit_ids={u.unit_id for u in units if u.unit_id not in incomplete},
        scenario_preflights={str(i): {'status': status, 'fresh_target_calls': fresh} for i, (status, fresh) in enumerate(reports)})


class VerificationAllocationTests(unittest.TestCase):
    def test_only_completed_rejected_source_checks_unlock_replacements(self):
        for status, fresh, incomplete, expected in (
                ('rejected', 0, (), 1), ('rejected', 1, (), 0),
                ('rejected', 0, ('0',), 0), ('unresolved', 0, (), 0),
                ('pending', 0, (), 0), ('passed', 5, (), 0),
                ('not_required', 5, (), 0)):
            with self.subTest(status=status, fresh=fresh, incomplete=incomplete):
                allocation = verification_allocation(state_for([(status, fresh)], incomplete=incomplete))
                self.assertEqual(allocation['remaining_eligible'], expected)
                self.assertEqual(allocation['started'], 1)

    def test_replacement_rejections_cannot_expand_capacity(self):
        state = state_for([('rejected', 0), ('rejected', 0)])
        allocation = verification_allocation(state)
        self.assertEqual(allocation['unlocked_replacements'], 1)
        self.assertEqual(allocation['remaining_eligible'], 0)
        self.assertEqual(allocation['rejected_source_preflights'], 2)
        self.assertEqual(verification_allocation(state_for([('rejected', 0)], capacity=0))['remaining_eligible'], 0)
        self.assertEqual(verification_allocation(state_for([], base=0))['remaining_eligible'], 0)

    def test_later_rejection_cannot_authorize_earlier_start(self):
        state = state_for([('rejected', 0), ('passed', 5)], terminals={0:15})
        # Second start is sequence 11; first rejection only became known at 15.
        self.assertEqual(verification_allocation(state, before_sequence=11)['remaining_eligible'], 0)
        self.assertEqual(verification_allocation(state, before_sequence=16)['remaining_eligible'], 0)
        self.assertEqual(verification_allocation(state_for([('rejected', 0)], terminals={0:15}),
                                                before_sequence=15)['remaining_eligible'], 0)

    def test_reducer_rejects_unearned_and_excess_starts(self):
        validate_search_policy(state_for([('rejected', 0), ('passed', 5)]))
        for reports, terminals in (([('passed', 5), ('passed', 5)], None),
                                   ([('rejected', 0), ('passed', 5)], {0:15})):
            with self.subTest(reports=reports, terminals=terminals):
                with self.assertRaisesRegex(JournalCorrupt, 'prior rejected source preflight'):
                    validate_search_policy(state_for(reports, terminals=terminals))
        with self.assertRaisesRegex(JournalCorrupt, 'exceeds its funded allocation'):
            validate_search_policy(state_for([('rejected', 0)] * 3))

    def test_frozen_plan_without_replacement_allowance_keeps_exact_limits(self):
        state = state_for([('rejected', 0)], capacity=0)
        before = verification_allocation(state)
        config = state.manifest['normalized_config']
        original = funded_work_plan(config, [{}], [])
        del config['experiment']['verification_preflight_replacements']
        self.assertEqual(funded_work_plan(config, [{}], []), original)
        self.assertEqual(verification_allocation(state), before)
        validate_search_policy(state)

    def test_entire_replacement_vectors_are_funded_before_any_dispatch(self):
        config = dryrun_config('nihilism', Path('/tmp/allocation-proof'))
        original = funded_work_plan(config, [{}], [])
        config['experiment']['verification_preflight_replacements'] = 2
        expanded = funded_work_plan(config, [{}], [])
        before, after = funded_call_limits(original), funded_call_limits(expanded)
        maximum = expanded['verification'][1]
        for role, value in maximum.to_dict().items():
            self.assertEqual(after.to_dict()[role] - before.to_dict()[role], 2 * value)
            if value:
                self.assertFalse(maximum.fits(replace(maximum, **{role: value - 1})))
        remaining = after
        for count, vector in expanded.values():
            for _ in range(count):
                self.assertTrue(vector.fits(remaining))
                remaining = RoleCallVector(**{role: n - vector.to_dict()[role]
                                             for role, n in remaining.to_dict().items()})
        self.assertEqual(remaining, RoleCallVector())


if __name__ == '__main__':
    unittest.main()
