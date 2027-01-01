"""Compare singleton verification on held-out queries under synthetic noise."""
import itertools
import json
import random

from agi_ai.mapping_verification import verify_mapping
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import calibrate


def run(trials=100):
    maps = tuple(Mapping(b"0123", p) for p in itertools.permutations(range(4)))
    queries = tuple(Query(op, a, b, c) for op, a, b, c in
                    itertools.product("+-", b"0123", b"0123", range(2)))
    rows = []
    for noise in (0, .1, .25, .45):
        rng = random.Random(2027)
        accepted = false_accept = correct_accept = calls = calibration_calls = 0
        for _ in range(trials):
            truth, wrong = rng.sample(maps, 2)
            calibration = calibrate((rng.random() >= noise, rng.random() >= noise)
                                     for _ in range(8192))
            calibration_calls += 2 * calibration.pairs
            held = tuple(rng.sample(queries, 8))
            for proposed in (truth, wrong):
                def observe(q, truth=truth, rng=rng, noise=noise):
                    value = truth.predict(q)
                    if rng.random() < noise:
                        alternatives = sorted({m.predict(q) for m in maps} - {value})
                        if alternatives:
                            value = rng.choice(alternatives)
                    return Observation(q, *value)

                result = verify_mapping(proposed, held, observe, calibration)
                calls += result.observations
                accepted += result.accepted
                correct_accept += result.accepted and proposed == truth
                false_accept += result.accepted and proposed != truth
        rows.append({"noise": noise, "trials": trials, "correct_accept": correct_accept,
                         "false_accept": false_accept, "total_accepted": accepted,
                         "response_calls": calls, "calibration_calls": calibration_calls})
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
