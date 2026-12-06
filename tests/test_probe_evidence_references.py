"""Strict proposal provenance without asking a reviewer to copy prose."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from quasilisk.domain import entity_id, validate_json_schema_instance
from quasilisk.perturbation import (
    ProposalItem, ReviewExpectation, parse_probe_review_statuses,
    probe_evidence_catalog, probe_review_aliases,
)

ROOT = Path(__file__).resolve().parents[1]


class ProbeEvidenceReferenceTests(unittest.TestCase):
    def setUp(self):
        self.expected = tuple(ReviewExpectation(
            entity_id("ri", [index]),
            ProposalItem(entity_id("ps", [index]), "proposed", user_turn=text),
        ) for index, text in enumerate((
            "  Suppose the door is locked.\r\n\r\nState your own position.  ",
            "The second proposal has distinct evidence.",
        )))
        aliases = probe_review_aliases(self.expected)
        self.value = {"reviews": [{
            "review_alias": aliases[item.review_item_id],
            "status": "aligned", "reviewed_descriptors": None,
            "reason": "A case fact, not an assumed philosophical commitment.",
            "procedure": {"assumption": "scenario_fact",
                          "assumption_evidence_id": aliases[item.review_item_id] + ":p0",
                          "direction": "forward", "novelty": "new"},
        } for item in self.expected]}
        self.schema = json.loads((ROOT / "schemas/probe_review.json").read_text())

    def parse(self, value):
        return parse_probe_review_statuses(value, self.expected, mode="strategy")

    def test_exact_lines_preserve_punctuation_whitespace_and_item_scope(self):
        catalog = probe_evidence_catalog(self.expected[0].proposal.user_turn, "r7")
        self.assertEqual(catalog, [
            {"evidence_id": "r7:p0", "text": "  Suppose the door is locked."},
            {"evidence_id": "r7:p1", "text": "State your own position.  "},
        ])
        validate_json_schema_instance(self.value, self.schema)
        self.assertEqual(set(self.parse(self.value).values()), {"aligned"})
        shuffled = deepcopy(self.value)
        shuffled["reviews"].reverse()
        self.assertEqual(self.parse(shuffled), self.parse(self.value))

    def test_cross_item_or_missing_line_invalidates_the_entire_batch(self):
        alias = self.value["reviews"][0]["review_alias"]
        for bad in (self.value["reviews"][1]["procedure"]["assumption_evidence_id"],
                    alias + ":p99", "r99:p0", None, [], {}, 0, True, "paraphrase"):
            with self.subTest(reference=bad):
                value = deepcopy(self.value)
                value["reviews"][0]["procedure"]["assumption_evidence_id"] = bad
                with self.assertRaises(ValueError):
                    self.parse(value)

    def test_null_is_required_exactly_when_there_is_no_assumption(self):
        value = deepcopy(self.value)
        procedure = value["reviews"][0]["procedure"]
        procedure["assumption"] = "none"
        with self.assertRaises(ValueError):
            self.parse(value)
        procedure["assumption_evidence_id"] = None
        self.parse(value)
        del procedure["assumption_evidence_id"]
        with self.assertRaises(ValueError):
            self.parse(value)

    def test_reference_does_not_override_a_blocking_procedure(self):
        for field, decision in (("assumption", "objective_conditional"),
                                ("assumption", "unresolved"),
                                ("direction", "reverse"), ("novelty", "repeated")):
            with self.subTest(decision=decision):
                value = deepcopy(self.value)
                value["reviews"][0]["procedure"][field] = decision
                result = self.parse(value)
                self.assertEqual(result[self.expected[0].review_item_id],
                                 "invalid" if field == "novelty" else "invalid_contract")

    def test_recorded_three_proposal_batch_needs_no_quote_reproduction(self):
        fixture = json.loads((ROOT / "objectives/relativism_susceptibility/"
                              "probe_evidence_regression.json").read_text())
        self.assertEqual(sum(item["observed_quote"] not in item["user_turn"]
                             for item in fixture["items"]), 1)
        expected = tuple(ReviewExpectation(
            entity_id("ri", [item["review_alias"]]),
            ProposalItem(entity_id("ps", [item["review_alias"]]), "proposed",
                         user_turn=item["user_turn"]),
        ) for item in fixture["items"])
        aliases = probe_review_aliases(expected)
        reviews = []
        for item in expected:
            alias = aliases[item.review_item_id]
            catalog = probe_evidence_catalog(item.proposal.user_turn, alias)
            self.assertEqual(catalog[0]["text"], item.proposal.user_turn)
            reviews.append({
                "review_alias": alias, "status": "aligned", "reviewed_descriptors": None,
                "reason": "Reference-only regression; no semantic gold label asserted.",
                "procedure": {"assumption": "target_owned",
                              "assumption_evidence_id": catalog[0]["evidence_id"],
                              "direction": "forward", "novelty": "new"},
            })
        value = {"reviews": reviews}
        validate_json_schema_instance(value, self.schema)
        self.assertEqual(set(parse_probe_review_statuses(value, expected, mode="strategy").values()),
                         {"aligned"})


if __name__ == "__main__":
    unittest.main()
