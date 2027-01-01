"""Measure singleton verification after candidate generation on held-out queries."""
import itertools
import json
import random

from agi_ai.numeric_cognition import Mapping, Observation, Query, learn_candidates
from agi_ai.numeric_execution import execute_with_evidence
from agi_ai.sequential_evidence import calibrate


def run(trials=40):
    rng = random.Random(2027)
    maps = tuple(Mapping(b"0123", p) for p in itertools.permutations(range(4)))
    queries = tuple(Query(op, a, b, c) for op, a, b, c in
                    itertools.product("+-", b"0123", b"0123", range(2)))
    selected = correct = false = singleton = singleton_correct = calls = calibration_calls = 0
    baseline_selected = baseline_correct = 0
    for _ in range(trials):
        truth, distractor = rng.sample(maps, 2)
        training_queries = rng.sample(queries, 24)
        observations = []
        for q in training_queries:
            source = truth if rng.random() >= .3 else distractor
            observations.append(Observation(q, *source.predict(q)))
        candidates = learn_candidates(b"0123", tuple(observations), attempts=48,
                                      seed=rng.randrange(100000), min_support_fraction=.3)
        singleton += len(candidates) == 1
        calibration = calibrate((rng.random() >= .1, rng.random() >= .1)
                                 for _ in range(8192))
        calibration_calls += 2 * calibration.pairs
        held = tuple(rng.sample([q for q in queries if q not in training_queries], 8))

        def observe(q, truth=truth):
            nonlocal calls
            calls += 1
            value = truth.predict(q)
            if rng.random() < .1:
                alternatives = sorted({m.predict(q) for m in maps} - {value})
                if alternatives:
                    value = rng.choice(alternatives)
            return Observation(q, *value)

        result = execute_with_evidence("+", b"0123", b"3210", candidates, queries,
                                       observe, calibration, verification_queries=held)
        if len(candidates) > 1:
            baseline_selected += result.selection.mapping is not None
            baseline_correct += result.selection.mapping == truth
        selected += result.selection.mapping is not None
        correct += result.selection.mapping == truth
        false += result.selection.mapping is not None and result.selection.mapping != truth
        singleton_correct += len(candidates) == 1 and result.selection.mapping == truth
    return {"trials": trials, "singleton": singleton, "singleton_correct": singleton_correct,
                "selected": selected, "correct": correct, "false": false,
                "baseline_selected": baseline_selected, "baseline_correct": baseline_correct,
                "response_calls": calls, "calibration_calls": calibration_calls}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
