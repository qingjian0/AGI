"""CPU benchmark for candidate selection with independent synthetic responses."""
import itertools
import json
import random

from agi_ai.active_mapping import select_active_mapping
from agi_ai.numeric_cognition import Candidate, Mapping, Observation, Query
from agi_ai.sequential_evidence import calibrate


def run(trials=100):
    maps = tuple(Mapping(b"0123", p) for p in itertools.permutations(range(4)))
    candidates = tuple(Candidate(m, 1, 1) for m in maps)
    queries = tuple(Query(op, a, b, c) for op in "+-"
                    for a in b"0123" for b in b"0123" for c in range(2))
    rows = []
    for noise in (0, .05, .1, .2, .3, .45):
        rng = random.Random(2027)
        selected = correct = calls = calibration_calls = 0
        for _ in range(trials):
            truth = rng.choice(maps)
            calibration = calibrate(
                (rng.random() >= noise, rng.random() >= noise) for _ in range(8192)
            )
            calibration_calls += 2 * calibration.pairs

            def observe(q, truth=truth, rng=rng, noise=noise):
                nonlocal calls
                calls += 1
                value = truth.predict(q)
                if rng.random() < noise:
                    alternatives = sorted({m.predict(q) for m in maps} - {value})
                    if alternatives:
                        value = rng.choice(alternatives)
                return Observation(q, *value)

            result = select_active_mapping(candidates, queries, observe, calibration)
            selected += result.mapping is not None
            correct += result.mapping == truth
        rows.append({"noise": noise, "trials": trials, "selected": selected, "correct": correct,
                         "mean_response_calls": calls / trials,
                         "mean_calibration_calls": calibration_calls / trials})
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
