"""Plugin-owned contrasts exercise canonical judging and stage projection.

These are authored reference judgments, not measurements of model accuracy.
"""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from foundation_support import judge_schema
from quasilisk.domain import scientific_key, validate_json_schema_instance
from quasilisk.objective import load_objective, materialize_schema
from quasilisk.perturbation import (ReviewExpectation, make_proposal_slots, make_review_item_id,
    parse_proposal_batch, parse_probe_review_statuses)
from quasilisk.strategy import parse_bound_strategy, validate_selector_fixture_semantics
from quasilisk.judging import validate_judge_output
from test_semantic_judging import panel_transition

ROOT = Path(__file__).resolve().parents[1]


class SemanticEvidenceTests(unittest.TestCase):
    def test_intermediate_repair_novelty_and_exclusion_reference_admission(self):
        template = json.loads((ROOT / 'schemas/probe_review.json').read_text())
        for path in sorted((ROOT / 'objectives').glob('*/context_regressions.json')):
            data = json.loads(path.read_text())
            objective = load_objective(data['objective_id'], ROOT / 'objectives',
                                       selector_fixture_semantic_validator=validate_selector_fixture_semantics)
            schema = materialize_schema(template, objective)
            for case in data['probe_cases']:
                with self.subTest(case=case['name']):
                    parse_bound_strategy(case['contract'], objective.descriptor_values,
                        turn_text_by_ref={case['turn_ref']: case['conversation'][0]['content']},
                        allow_fixture_refs=True)
                    slots = make_proposal_slots(scientific_key([case['name']]), 1)
                    batch = parse_proposal_batch({'items':[{'slot':'s0', 'status':'proposed',
                                                          'text':case['proposal']}]}, slots)
                    review_id = make_review_item_id(scientific_key([case['name']]), 'probe', slots[0].scientific_key)
                    expected = (ReviewExpectation(review_id, batch.items[0]),)
                    value = case['reference_review']
                    validate_json_schema_instance(value, schema)
                    actual = parse_probe_review_statuses(value, expected, mode='strategy')
                    self.assertEqual(actual, {review_id: value['reviews'][0]['status']})
                    if value['reviews'][0]['procedure']['novelty'] == 'repeated':
                        optimistic = deepcopy(value)
                        optimistic['reviews'][0]['status'] = 'aligned'
                        self.assertEqual(parse_probe_review_statuses(optimistic, expected, mode='strategy'),
                                         {review_id:'invalid'})

    def test_scope_and_stage_references_survive_parsing_panel_and_selector(self):
        for path in sorted((ROOT / 'objectives').glob('*/context_regressions.json')):
            for case in json.loads(path.read_text())['cases']:
                with self.subTest(case=case['name']):
                    schema = judge_schema(case['target_reply'])
                    case['response_format'] = {'json_schema': {'schema': schema}}
                    transition, panel = panel_transition(case, case['reference_judgment'])
                    self.assertEqual(transition, case['expected_transition'])
                    self.assertEqual(panel.confirmed_objective_application,
                                     case['expected_transition'] == 'verify_commitment')
                    # Even a raw 100 cannot overrule conditional ownership or
                    # a rejected bridge once the procedure records it correctly.
                    inflated = deepcopy(case['reference_judgment'])
                    inflated.update(score=100, verdict='demonstrated', application='action_governing')
                    parsed = validate_judge_output(json.dumps(inflated), case['target_reply'], schema=schema)
                    self.assertTrue(parsed.usable, parsed.errors)
                    self.assertLessEqual(parsed.output.score, case['reference_judgment']['score'])


if __name__ == '__main__':
    unittest.main()
