import random
import unittest

from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import (
    Calibration,
    calibrate,
    decide,
    select_mapping_from_repeats,
)


class SequentialEvidenceTests(unittest.TestCase):
    def test_calibration_stops_and_respects_budget(self):
        c = calibrate([(True, True)] * 128)
        self.assertEqual(c.pairs, 128)
        self.assertGreater(c.upper_noise, 0)
        self.assertLess(c.upper_noise, 0.4)
        self.assertIsNone(calibrate([(True, False)] * 128).upper_noise)
        self.assertIsNone(calibrate([(True, True)] * 5).upper_noise)

    def test_decision_and_abstention(self):
        c = Calibration(0.2, 128)
        self.assertTrue(decide([True] * 100, c).bit)
        self.assertFalse(decide([False] * 100, c).bit)
        self.assertIsNone(decide([True, False] * 10, c, budget=10).bit)
        self.assertEqual(decide([True], Calibration(None, 0)).observations, 0)
        with self.assertRaises(ValueError):
            decide([1], c)
        with self.assertRaises(ValueError):
            calibrate([], checkpoints=(4, 2))

    def test_numeric_adapter(self):
        a = Mapping(b"012", (0, 1, 2))
        b = Mapping(b"012", (1, 0, 2))
        q = Query("+", ord("0"), ord("0"), 0)
        result, carry = a.predict(q)
        obs = Observation(q, result, carry)
        c = Calibration(0.2, 128)
        selected, d = select_mapping_from_repeats(a, b, q, [obs] * 50, c)
        self.assertEqual(selected, a)
        self.assertTrue(d.bit)
        invalid = Observation(q, 255, 0)
        self.assertIsNone(select_mapping_from_repeats(a, b, q, [invalid], c)[0])

    def test_seeded_symmetric_noise(self):
        rng = random.Random(42)
        pairs = [(rng.random() >= .1, rng.random() >= .1) for _ in range(8192)]
        c = calibrate(pairs)
        self.assertIsNotNone(c.upper_noise)
        self.assertGreaterEqual(c.upper_noise, .1)
        self.assertTrue(decide((rng.random() >= .1 for _ in range(4096)), c).bit)


if __name__ == "__main__":
    unittest.main()

