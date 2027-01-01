import itertools
import unittest

from agi_ai.mapping_verification import verify_mapping
from agi_ai.numeric_cognition import Candidate, Mapping, Observation, Query
from agi_ai.numeric_execution import execute_with_evidence
from agi_ai.sequential_evidence import Calibration


class MappingVerificationTests(unittest.TestCase):
    def setUp(self):
        self.truth = Mapping(b"012", (0, 1, 2))
        self.other = Mapping(b"012", (1, 0, 2))
        self.queries = tuple(Query(op, a, b, c) for op, a, b, c in
                             itertools.product("+-", b"012", b"012", range(2)))
        self.calibration = Calibration(.2, 128)

    def observe(self, query):
        return Observation(query, *self.truth.predict(query))

    def test_singleton_execution(self):
        result = execute_with_evidence(
            "+", b"01", b"12", (Candidate(self.truth, 1, 1),), (),
            self.observe, self.calibration, verification_queries=self.queries,
        )
        self.assertEqual(result.output, self.truth.execute("+", b"01", b"12"))
        self.assertTrue(result.verification.accepted)
        self.assertGreater(result.verification.observations, 0)

    def test_wrong_mapping_rejected(self):
        result = verify_mapping(self.other, self.queries, self.observe, self.calibration)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "contradiction")

    def test_agreement_on_limited_queries_is_not_global_proof(self):
        agreeing = tuple(q for q in self.queries
                         if self.truth.predict(q) == self.other.predict(q))
        self.assertGreaterEqual(len(agreeing), 8)
        result = verify_mapping(self.other, agreeing[:8], self.observe, self.calibration)
        self.assertTrue(result.accepted)
        self.assertNotEqual(self.truth, self.other)

    def test_limits_and_duplicates(self):
        self.assertEqual(verify_mapping(
            self.truth, self.queries, self.observe, self.calibration, budget=1
        ).reason, "insufficient_evidence")
        self.assertEqual(verify_mapping(
            self.truth, self.queries[:1] * 8, self.observe, self.calibration
        ).reason, "insufficient_queries")
        self.assertFalse(verify_mapping(
            self.truth, self.queries, self.observe, Calibration(None, 0)
        ).accepted)
