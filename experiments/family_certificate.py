"""Compare held-query checks and family certification on paired candidates."""
import itertools
import json
import random
from time import perf_counter

from agi_ai.family_certificate import certify_mapping
from agi_ai.mapping_verification import verify_mapping
from agi_ai.numeric_cognition import Mapping, Observation, Query, learn_candidates
from agi_ai.sequential_evidence import calibrate


def run(trials=40):
    rng = random.Random(2027)
    maps = tuple(Mapping(b"0123", p) for p in itertools.permutations(range(4)))
    queries = tuple(Query(op, a, b, c) for op, a, b, c in
                    itertools.product("+-", b"0123", b"0123", range(2)))
    rows = {"held": {"correct": 0, "false": 0, "abstain": 0, "calls": 0},
            "family": {"correct": 0, "false": 0, "abstain": 0, "calls": 0}}
    singletons = calibration_calls = 0
    started = perf_counter()
    for _ in range(trials):
        truth, distractor = rng.sample(maps, 2)
        training = rng.sample(queries, 24)
        observations = tuple(Observation(q, *(truth if rng.random() >= .3 else distractor)
                                         .predict(q)) for q in training)
        candidates = learn_candidates(b"0123", observations, attempts=48,
                                      seed=rng.randrange(100000), min_support_fraction=.3)
        if len(candidates) != 1:
            continue
        singletons += 1
        proposal = candidates[0].mapping
        calibration = calibrate((rng.random() >= .1, rng.random() >= .1)
                                 for _ in range(8192))
        calibration_calls += 2 * calibration.pairs
        held = tuple(rng.sample([q for q in queries if q not in training], 8))
        noise_seed = rng.randrange(1000000)
        for method, row in rows.items():
            noise = random.Random(noise_seed)

            def observe(q, truth=truth, noise=noise):
                value = truth.predict(q)
                if noise.random() < .1:
                    alternatives = sorted({m.predict(q) for m in maps} - {value})
                    if alternatives:
                        value = noise.choice(alternatives)
                return Observation(q, *value)

            result = (verify_mapping(proposal, held, observe, calibration) if method == "held"
                      else certify_mapping(proposal, observe, calibration))
            row["calls"] += result.observations
            if not result.accepted:
                row["abstain"] += 1
            elif proposal == truth:
                row["correct"] += 1
            else:
                row["false"] += 1
    return {"trials": trials, "singletons": singletons, "calibration_calls": calibration_calls,
                "rows": rows, "elapsed_seconds": round(perf_counter() - started, 3)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
