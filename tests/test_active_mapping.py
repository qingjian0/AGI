import itertools
import random
import unittest

from agi_ai.active_mapping import select_active_mapping
from agi_ai.numeric_cognition import Candidate, Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration


class ActiveMappingTests(unittest.TestCase):
    def setUp(self):
        self.maps = tuple(Mapping(b"012", v) for v in itertools.permutations(range(3)))
        self.candidates = tuple(Candidate(m, 1, 1) for m in self.maps)
        self.queries = tuple(Query(op, a, b, c) for op in "+-"
                             for a in b"012" for b in b"012" for c in range(2))
        self.calibration = Calibration(.2, 128)

    def test_selects_every_mapping_and_accounts_for_cost(self):
        for truth in self.maps:
            calls = []

            def observe(q, truth=truth, calls=calls):
                calls.append(q)
                return Observation(q, *truth.predict(q))

            result = select_active_mapping(self.candidates, self.queries, observe, self.calibration)
            self.assertEqual(result.mapping, truth)
            self.assertEqual(result.observations, len(calls))
            self.assertEqual(result.observations, sum(p.observations for p in result.probes))

    def test_budget_and_invalid_response_abstain(self):
        truth = self.maps[0]
        def observe(q):
            return Observation(q, *truth.predict(q))
        result = select_active_mapping(self.candidates, self.queries, observe,
                                       self.calibration, budget=1)
        self.assertIsNone(result.mapping)
        self.assertEqual(result.observations, 1)
        result = select_active_mapping(self.candidates, self.queries,
                                       lambda q: Observation(q, 255, 0), self.calibration)
        self.assertEqual(result.reason, "invalid_response")
        result = select_active_mapping(self.candidates, (), observe, self.calibration)
        self.assertEqual(result.reason, "no_separator")

    def test_no_calibration_never_queries(self):
        def forbidden(q):
            self.fail("uncalibrated oracle call")
        result = select_active_mapping(self.candidates, self.queries, forbidden, Calibration(None, 0))
        self.assertIsNone(result.mapping)
        self.assertEqual(result.observations, 0)

    def test_seeded_binary_noise(self):
        rng = random.Random(81)
        truth = self.maps[0]
        pair = tuple(Candidate(m, 1, 1) for m in self.maps[:2])

        def observe(q):
            m = truth if rng.random() >= .1 else self.maps[1]
            return Observation(q, *m.predict(q))

        self.assertEqual(select_active_mapping(pair, self.queries, observe,
                                               self.calibration).mapping, truth)


if __name__ == "__main__":
    unittest.main()
