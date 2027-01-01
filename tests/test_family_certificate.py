import itertools
import unittest

from agi_ai.family_certificate import certify_mapping
from agi_ai.numeric_cognition import Candidate, Mapping, Observation, Query
from agi_ai.numeric_execution import execute_with_evidence
from agi_ai.sequential_evidence import Calibration


class FamilyCertificateTests(unittest.TestCase):
    def setUp(self):
        self.maps = tuple(Mapping(b"012", p) for p in itertools.permutations(range(3)))
        self.calibration = Calibration(.2, 128)

    def observe(self, q):
        return Observation(q, *self.maps[0].predict(q))

    def test_all_wrong_bijections_rejected(self):
        for mapping in self.maps:
            result = certify_mapping(mapping, self.observe, self.calibration)
            self.assertEqual(result.accepted, mapping == self.maps[0])
            self.assertEqual(result.family_size, 6)

    def test_budget_and_calibration(self):
        result = certify_mapping(self.maps[0], self.observe, self.calibration, budget=1)
        self.assertFalse(result.accepted)
        self.assertEqual(result.observations, 1)
        self.assertFalse(certify_mapping(self.maps[0], self.observe, Calibration(None, 0)).accepted)
        result = certify_mapping(self.maps[0], self.observe, self.calibration, max_mappings=2)
        self.assertEqual(result.reason, "family_budget_exceeded")

    def test_execution_is_opt_in(self):
        candidates = (Candidate(self.maps[0], 1, 1),)
        result = execute_with_evidence("+", b"01", b"12", candidates, (), self.observe,
                                       self.calibration, certify_singleton=True)
        self.assertEqual(result.output, self.maps[0].execute("+", b"01", b"12"))
        self.assertTrue(result.certificate.accepted)

    def test_wrong_query_is_rejected(self):
        def invalid(q):
            return Observation(Query("+", ord("0"), ord("0"), 0), 48, 0)
        result = certify_mapping(self.maps[0], invalid, self.calibration)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "invalid_response")
