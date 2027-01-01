import itertools
import random
import unittest

from agi_ai.mapping_discovery import discover_mapping
from agi_ai.numeric_cognition import Mapping, Observation
from agi_ai.sequential_evidence import Calibration


class MappingDiscoveryTests(unittest.TestCase):
    def test_all_small_permutations(self):
        for size in (2, 3, 4, 5):
            symbols = bytes(range(size))
            for values in itertools.permutations(range(size)):
                truth = Mapping(symbols, values)

                def observe(q, truth=truth):
                    return Observation(q, *truth.predict(q))

                result = discover_mapping(symbols, observe, Calibration(0, 0))
                self.assertEqual(result.mapping, truth)
                self.assertLessEqual(result.unique_queries, size**2)
                self.assertEqual(result.observations, result.unique_queries)

    def test_noisy_and_budget(self):
        truth = Mapping(b"012345", (3, 1, 5, 0, 2, 4))
        rng = random.Random(42)

        def observe(q):
            value, carry = truth.predict(q)
            if rng.random() < .1:
                carry = 1 - carry
            return Observation(q, value, carry)

        result = discover_mapping(truth.symbols, observe, Calibration(.2, 128), budget=10000)
        self.assertEqual(result.mapping, truth)
        result = discover_mapping(truth.symbols, observe, Calibration(.2, 128), budget=1)
        self.assertIsNone(result.mapping)
        self.assertEqual(result.reason, "budget_exhausted")

    def test_invalid_and_uncalibrated(self):
        def forbidden(q):
            self.fail("uncalibrated discovery queried the oracle")

        self.assertEqual(discover_mapping(b"01", forbidden, Calibration(None, 0)).reason,
                         "uncalibrated")
        with self.assertRaises(ValueError):
            discover_mapping(b"001", forbidden, Calibration(0, 0))

        def invalid(q):
            return Observation(q, 255, 0)

        self.assertEqual(discover_mapping(b"01", invalid, Calibration(0, 0)).reason,
                         "invalid_response")

    def test_non_arithmetic_oracle_abstains(self):
        def broken(q):
            return Observation(q, q.left, 0)

        self.assertIsNone(discover_mapping(b"0123", broken, Calibration(0, 0)).mapping)
