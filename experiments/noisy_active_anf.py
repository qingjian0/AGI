"""Analytic and Monte Carlo majority-vote reliability for noisy ANF queries."""
from __future__ import annotations

import json
import math
import random


QUERY_COUNT = 93
NOISE_RATES = (0.05, 0.10, 0.20)
REPETITIONS = (1, 3, 5, 9, 15)


def majority_error_probability(noise_rate: float, repetitions: int) -> float:
    """Exact probability that an odd-size majority vote flips one query label."""
    if not math.isfinite(noise_rate) or not 0.0 <= noise_rate <= 0.5:
        raise ValueError("noise_rate must be finite and in [0, 0.5]")
    if type(repetitions) is not int or repetitions < 1 or repetitions % 2 == 0:
        raise ValueError("repetitions must be a positive odd integer")
    first_error_count = repetitions // 2 + 1
    return math.fsum(
        math.comb(repetitions, errors)
        * noise_rate**errors
        * (1.0 - noise_rate) ** (repetitions - errors)
        for errors in range(first_error_count, repetitions + 1)
    )


def run(trials: int = 2_000, seed: int = 2027) -> dict[str, object]:
    """Return exact binomial probabilities and reproducible Monte Carlo checks."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    rng = random.Random(seed)
    results = []
    for noise_rate in NOISE_RATES:
        for repetitions in REPETITIONS:
            per_query_error = majority_error_probability(noise_rate, repetitions)
            exact_all_correct = (1.0 - per_query_error) ** QUERY_COUNT
            successes = sum(
                all(rng.random() >= per_query_error for _ in range(QUERY_COUNT))
                for _ in range(trials)
            )
            results.append({
                "noise_rate": noise_rate,
                "repetitions_per_query": repetitions,
                "majority_error_per_query": per_query_error,
                "exact_all_93_correct_probability": exact_all_correct,
                "monte_carlo_successes": successes,
                "monte_carlo_trials": trials,
                "monte_carlo_rate": successes / trials,
            })
    return {
        "config": {
            "query_count": QUERY_COUNT,
            "noise_rates": list(NOISE_RATES),
            "repetitions": list(REPETITIONS),
            "trials_per_setting": trials,
            "seed": seed,
            "independent_label_flips": True,
            "odd_repetition_majority": True,
        },
        "results": results,
        "interpretation": (
            "All-query exact recovery requires all 93 majority-voted labels to be "
            "correct. Redundant-equation decoding is not included."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
