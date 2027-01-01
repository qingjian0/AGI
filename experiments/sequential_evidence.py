"""Seeded binary-flip simulation of the opt-in evidence interface."""
import json
import random

from agi_ai.sequential_evidence import calibrate, decide


def run(trials=100, decisions=8):
    rows = []
    for p in (.05, .1, .2, .3, .45):
        rng = random.Random(2027)
        completed = correct = cost = 0
        for _ in range(trials):
            pairs = ((rng.random() >= p, rng.random() >= p) for _ in range(8192))
            calibration = calibrate(pairs)
            cost += 2 * calibration.pairs
            if calibration.upper_noise is None:
                continue
            all_correct = True
            all_done = True
            for _ in range(decisions):
                truth = bool(rng.getrandbits(1))
                votes = (truth if rng.random() >= p else not truth for _ in range(4096))
                result = decide(votes, calibration, decisions=decisions)
                cost += result.observations
                all_done &= result.bit is not None
                all_correct &= result.bit == truth
            completed += all_done
            correct += all_done and all_correct
        rows.append({"noise": p, "trials": trials, "decisions": decisions, "completed": completed,
                         "correct": correct, "mean_observations": cost / trials})
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

