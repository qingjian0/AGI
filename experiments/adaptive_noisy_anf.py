"""Sequential likelihood-ratio stopping for noisy Boolean ANF observations."""
from __future__ import annotations

import json
import math
import random


def stopping_boundary(
    noise_rate: float,
    *,
    query_count: int = 93,
    familywise_alpha: float = 0.01,
) -> int:
    """Return a symmetric random-walk boundary for a union-bound error budget.

    Each correct observation adds +1 and each flipped observation adds -1.
    The log-likelihood increment is log((1-p)/p); the boundary is selected so
    exp(-h * increment) <= familywise_alpha / query_count.
    """
    if not math.isfinite(noise_rate) or not 0.0 < noise_rate < 0.5:
        raise ValueError("noise_rate must be finite and strictly between 0 and 0.5")
    if type(query_count) is not int or query_count < 1:
        raise ValueError("query_count must be a positive integer")
    if not math.isfinite(familywise_alpha) or not 0.0 < familywise_alpha < 1.0:
        raise ValueError("familywise_alpha must be finite and in (0, 1)")
    log_likelihood_step = math.log((1.0 - noise_rate) / noise_rate)
    return math.ceil(
        math.log(query_count / familywise_alpha) / log_likelihood_step
    )


def run(
    trials: int = 2_000,
    seed: int = 2027,
    *,
    query_count: int = 93,
    familywise_alpha: float = 0.01,
) -> dict[str, object]:
    """Simulate confidence-based stopping and report success and observation cost."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    rng = random.Random(seed)
    results = []
    for noise_rate in (0.05, 0.10, 0.20):
        boundary = stopping_boundary(
            noise_rate,
            query_count=query_count,
            familywise_alpha=familywise_alpha,
        )
        successes = 0
        total_observations = 0
        for _ in range(trials):
            all_correct = True
            for _ in range(query_count):
                score = 0
                while abs(score) < boundary:
                    score += 1 if rng.random() >= noise_rate else -1
                    total_observations += 1
                all_correct = all_correct and score > 0
            successes += int(all_correct)
        results.append({
            "noise_rate": noise_rate,
            "stopping_boundary": boundary,
            "familywise_error_budget": familywise_alpha,
            "observations_per_model_mean": total_observations / trials,
            "observations_per_query_mean": total_observations / (trials * query_count),
            "exact_recoveries": successes,
            "trials": trials,
            "monte_carlo_exact_recovery_rate": successes / trials,
            "union_bound_exact_recovery_lower_bound": 1.0 - familywise_alpha,
        })
    return {
        "config": {
            "query_count": query_count,
            "familywise_alpha": familywise_alpha,
            "trials": trials,
            "seed": seed,
            "noise_rates": [0.05, 0.10, 0.20],
            "observation_model": "independent symmetric Bernoulli label flips",
        },
        "results": results,
        "interpretation": (
            "The stopping rule assumes a known noise rate and independent flips. "
            "The union bound controls the probability that any query is decoded "
            "incorrectly; the simulation measures finite-sample behavior."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
