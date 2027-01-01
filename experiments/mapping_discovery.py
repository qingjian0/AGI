"""Seeded discovery of unknown digit mappings from addition observations."""
import json
import random
from time import perf_counter

from agi_ai.mapping_discovery import discover_mapping
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration


def run():
    rows = []
    for size in (4, 8, 16, 32, 64, 128, 256):
        trials = 20 if size <= 64 else 5
        for noise in (0, .1):
            rng = random.Random(2027)
            correct = false = abstain = calls = unique = held_hits = 0
            start = perf_counter()
            for _ in range(trials):
                values = list(range(size))
                rng.shuffle(values)
                truth = Mapping(bytes(range(size)), tuple(values))

                def observe(q, truth=truth, rng=rng, noise=noise):
                    value, carry = truth.predict(q)
                    if rng.random() < noise:
                        carry = 1 - carry
                    return Observation(q, value, carry)

                result = discover_mapping(
                    truth.symbols, observe, Calibration(.2 if noise else 0, 0), budget=250000
                )
                calls += result.observations
                unique += result.unique_queries
                correct += result.mapping == truth
                false += result.mapping is not None and result.mapping != truth
                abstain += result.mapping is None
                if result.mapping is not None:
                    for _ in range(50):
                        q = Query(rng.choice("+-"), rng.randrange(size), rng.randrange(size),
                                  rng.randrange(2))
                        held_hits += result.mapping.predict(q) == truth.predict(q)
            rows.append({"size": size, "noise": noise, "trials": trials, "correct": correct,
                             "false": false, "abstain": abstain, "mean_queries": unique / trials,
                             "mean_observations": calls / trials, "held_correct": held_hits,
                             "seconds": round(perf_counter() - start, 4)})
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
