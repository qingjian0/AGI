import importlib.util
import itertools
import unittest

from agi_ai.numeric_cognition import Candidate, Mapping, Observation, Query
from agi_ai.numeric_execution import execute_with_evidence
from agi_ai.sequential_evidence import Calibration


def fixture():
    maps = tuple(Mapping(b"012", p) for p in itertools.permutations(range(3)))
    candidates = tuple(Candidate(m, 1, 1) for m in maps)
    queries = tuple(Query(op, a, b, c) for op in "+-"
                    for a in b"012" for b in b"012" for c in range(2))
    return maps, candidates, queries


class NumericExecutionTests(unittest.TestCase):
    def test_all_mappings_execute_with_carries(self):
        maps, candidates, queries = fixture()
        for truth in maps:
            def observe(q, truth=truth):
                return Observation(q, *truth.predict(q))

            result = execute_with_evidence(
                "+", b"012", b"210", candidates, queries, observe, Calibration(.2, 128)
            )
            self.assertEqual(result.selection.mapping, truth)
            self.assertEqual(result.output, truth.execute("+", b"012", b"210"))

    def test_abstains_without_calibration_or_budget(self):
        maps, candidates, queries = fixture()

        def observe(q):
            return Observation(q, *maps[0].predict(q))

        result = execute_with_evidence(
            "-", b"01", b"12", candidates, queries, observe, Calibration(None, 0)
        )
        self.assertIsNone(result.output)
        self.assertEqual(result.selection.observations, 0)
        result = execute_with_evidence(
            "-", b"01", b"12", candidates, queries, observe, Calibration(.2, 128), budget=1
        )
        self.assertIsNone(result.output)
        self.assertEqual(result.selection.observations, 1)

    def test_invalid_input_never_queries(self):
        _, candidates, queries = fixture()

        def forbidden(q):
            self.fail("invalid input reached oracle")

        with self.assertRaises(ValueError):
            execute_with_evidence("+", b"9", b"0", candidates, queries, forbidden,
                                  Calibration(.2, 128))
        with self.assertRaises(ValueError):
            execute_with_evidence("+", b"00", b"0", candidates, queries, forbidden,
                                  Calibration(.2, 128))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_core_entrypoint(self):
        import torch

        from agi_ai.core import Core

        maps, candidates, queries = fixture()
        model = Core(8)
        before = {k: v.clone() for k, v in model.state_dict().items()}

        def observe(q):
            return Observation(q, *maps[0].predict(q))

        result = model.execute_numeric(
            "+", b"12", b"21", candidates, queries, observe, Calibration(.2, 128)
        )
        self.assertEqual(result.output, maps[0].execute("+", b"12", b"21"))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
