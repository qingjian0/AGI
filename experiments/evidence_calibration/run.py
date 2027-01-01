"""Compare marginal and joint evidence learning on paired frozen simulations."""
import json
import random
from collections import Counter

from agi_ai.evidence_calibration import EvidenceCalibration
from agi_ai.numeric_cognition import Candidate, Evidence, Mapping, Observation, Query

CHANNELS = tuple(f"source{i}" for i in range(5))
SYMBOLS = b"0123456789"
A = Mapping(SYMBOLS, tuple(range(10)))
B = Mapping(SYMBOLS, (0, 1, 7, 3, 4, 5, 6, 2, 8, 9))
CANDIDATES = (Candidate(A, 0, 0), Candidate(B, 0, 0))
QUERIES = tuple(q for x in SYMBOLS for y in SYMBOLS for op in "+-"
                if A.predict(q := Query(op, x, y, 0)) != B.predict(q))


def pattern(rng, scenario):
    if scenario == "independent":
        return tuple(rng.random() > .2 for _ in CHANNELS)
    first, second, third = (rng.random() > .2 for _ in range(3))
    if scenario == "common_shift":
        return (first,) * 5
    if scenario == "reversed_shift":
        return (not first,) * 3 + (second, third)
    return (first,) * 3 + (second, third)


def main():
    for seed in (271, 349, 503):
        rng = random.Random(seed)
        for regime in ("cloned", "independent"):
            calibration = EvidenceCalibration.fit(
                CHANNELS, tuple(pattern(rng, regime) for _ in range(500)))
            for scenario in (regime, "common_shift", "reversed_shift"):
                counters = {f"{kind}@{threshold}": Counter()
                            for kind in ("independent", "joint") for threshold in (.51, .9)}
                for _ in range(4000):
                    target = rng.choice((A, B))
                    other = B if target == A else A
                    correctness = pattern(rng, scenario)
                    ev = tuple(Evidence(c, Observation(q, *(target if right else other).predict(q)))
                               for c, right, q in zip(CHANNELS, correctness,
                                                     rng.sample(QUERIES, 5), strict=True))
                    for key, counter in counters.items():
                        kind, threshold = key.split("@")
                        chosen = calibration.select(CANDIDATES, ev, confidence=float(threshold),
                                                    independent=kind == "independent")
                        counter["reject" if chosen is None else
                                "correct" if chosen == target else "wrong"] += 1
                print(json.dumps({"seed": seed, "calibration": regime, "scenario": scenario,
                                      "calibration_episodes": 500, "test_episodes": 4000,
                                      "counts": calibration.counts,
                                      "metrics": {k: dict(v) for k, v in counters.items()}},
                                 sort_keys=True))


if __name__ == "__main__":
    main()
