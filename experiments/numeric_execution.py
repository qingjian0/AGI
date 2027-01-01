"""End-to-end numeric candidate generation and evidence-gated execution."""
import itertools
import json
import random

from agi_ai.numeric_cognition import Mapping, Observation, Query, learn_candidates
from agi_ai.numeric_execution import execute_with_evidence
from agi_ai.sequential_evidence import calibrate


def run(trials=40):
    rng = random.Random(2027)
    maps = tuple(Mapping(b"0123", p) for p in itertools.permutations(range(4)))
    queries = tuple(Query(op, a, b, c) for op in "+-"
                    for a in b"0123" for b in b"0123" for c in range(2))
    included = selected = correct = baseline = calls = calibration_calls = 0
    counts = {"empty": 0, "single": 0, "multiple": 0}
    for _ in range(trials):
        truth, distractor = rng.sample(maps, 2)
        observations = []
        for q in rng.sample(queries, 24):
            source = truth if rng.random() >= .3 else distractor
            observations.append(Observation(q, *source.predict(q)))
        candidates = learn_candidates(b"0123", tuple(observations), attempts=48,
                                      seed=rng.randrange(100000), min_support_fraction=.3)
        counts["empty" if not candidates else "single" if len(candidates) == 1 else "multiple"] += 1
        included += any(c.mapping == truth for c in candidates)
        baseline += bool(candidates and candidates[0].mapping == truth)
        calibration = calibrate((rng.random() >= .1, rng.random() >= .1)
                                 for _ in range(8192))
        calibration_calls += 2 * calibration.pairs

        def observe(q, truth=truth):
            nonlocal calls
            calls += 1
            answer = truth.predict(q)
            if rng.random() < .1:
                alternatives = sorted({m.predict(q) for m in maps} - {answer})
                if alternatives:
                    answer = rng.choice(alternatives)
            return Observation(q, *answer)

        result = execute_with_evidence("+", b"0123", b"3210", candidates, queries,
                                       observe, calibration)
        selected += result.selection.mapping is not None
        correct += result.selection.mapping == truth
    return {"trials": trials, "truth_in_candidates": included, "top_support_correct": baseline,
                "selected": selected, "correct": correct, "candidate_counts": counts, "response_calls": calls,
                "calibration_calls": calibration_calls}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
