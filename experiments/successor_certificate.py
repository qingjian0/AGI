"""Compare bounded enumeration with successor certification and scale alphabets."""
import json
import random
from time import perf_counter

from agi_ai.family_certificate import certify_mapping
from agi_ai.numeric_cognition import Mapping, Observation
from agi_ai.sequential_evidence import Calibration
from agi_ai.successor_certificate import certify_successor


def run(trials=20):
    rows = []
    for size in (4, 5, 6, 8, 16, 32, 64, 128, 256):
        for noise in (0, .1):
            methods = ("enumeration", "successor") if size <= 6 else ("successor",)
            for method in methods:
                rng = random.Random(2027)
                noise_rng = random.Random(12345)
                correct = false = abstain = calls = 0
                start = perf_counter()
                for _ in range(trials):
                    values = list(range(size))
                    rng.shuffle(values)
                    truth = Mapping(bytes(range(size)), tuple(values))
                    wrong_values = values.copy()
                    wrong_values[0], wrong_values[1] = wrong_values[1], wrong_values[0]
                    wrong = Mapping(truth.symbols, tuple(wrong_values))
                    for proposal in (truth, wrong):
                        def observe(q, truth=truth, noise_rng=noise_rng, noise=noise):
                            symbol, carry = truth.predict(q)
                            if noise_rng.random() < noise:
                                carry = 1 - carry
                            return Observation(q, symbol, carry)

                        result = (certify_mapping(proposal, observe, Calibration(.2, 0))
                                  if method == "enumeration" else
                                  certify_successor(proposal, observe, Calibration(.2, 0)))
                        calls += result.observations
                        correct += result.accepted and proposal == truth
                        false += result.accepted and proposal != truth
                        abstain += not result.accepted
                rows.append({"size": size, "noise": noise, "method": method, "trials": trials,
                                 "correct": correct, "false": false, "abstain": abstain,
                                 "calls": calls, "seconds": round(perf_counter() - start, 4)})
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
