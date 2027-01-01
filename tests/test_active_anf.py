import math

import pytest

from experiments.active_anf_rank import TERM_COUNT
from experiments.active_anf_rank import build_evaluation_rows
from experiments.active_anf_rank import gf2_rank
from experiments.active_anf_rank import run
from experiments.noisy_active_anf import majority_error_probability
from experiments.noisy_active_anf import run as run_noisy
from experiments.adaptive_noisy_anf import run as run_adaptive
from experiments.adaptive_noisy_anf import stopping_boundary


def test_structured_low_weight_anf_design_is_square_and_full_rank():
    rows = build_evaluation_rows()
    ids = [index for index in range(256) if index.bit_count() <= 3]

    assert TERM_COUNT == 93
    assert len(rows) == 256
    assert len(ids) == TERM_COUNT
    assert gf2_rank(rows, ids) == TERM_COUNT


def test_random_rank_baseline_is_deterministic():
    result = run(repeats=100)
    baselines = result["random_baselines"]

    assert [row["queries"] for row in baselines] == [93, 96, 100, 112, 128]
    assert [row["full_rank_count"] for row in baselines] == [23, 76, 93, 99, 100]
    assert [row["mean_rank"] for row in baselines] == [91.98, 92.75, 92.92, 92.99, 93.0]


def test_majority_error_probability_matches_exact_binomial_tail():
    assert majority_error_probability(0.20, 3) == pytest.approx(0.104)
    assert majority_error_probability(0.10, 5) == pytest.approx(0.00856)
    assert majority_error_probability(0.20, 15) == pytest.approx(0.004239749709824)


@pytest.mark.parametrize("repetitions", [0, 2, 4, -1])
def test_majority_vote_requires_positive_odd_repetition_count(repetitions):
    with pytest.raises(ValueError, match="positive odd"):
        majority_error_probability(0.1, repetitions)


def test_noisy_fixed_repetition_monte_carlo_is_reproducible():
    result = run_noisy(trials=2_000, seed=2027)
    lookup = {
        (row["noise_rate"], row["repetitions_per_query"]): row
        for row in result["results"]
    }
    assert lookup[(0.20, 15)]["monte_carlo_successes"] == 1362
    assert lookup[(0.20, 15)]["exact_all_93_correct_probability"] == pytest.approx(
        0.6735891303638297
    )
    assert lookup[(0.05, 9)]["monte_carlo_successes"] == 1993


def test_sequential_boundary_obeys_declared_error_budget():
    for noise_rate, expected in ((0.05, 4), (0.10, 5), (0.20, 7)):
        boundary = stopping_boundary(noise_rate)
        bound = math.exp(
            -boundary * math.log((1 - noise_rate) / noise_rate)
        )
        assert boundary == expected
        assert 93 * bound <= 0.01


def test_adaptive_noisy_observation_stopping_is_reproducible():
    result = run_adaptive(trials=2_000, seed=2027)
    rows = result["results"]
    assert [row["stopping_boundary"] for row in rows] == [4, 5, 7]
    assert [row["exact_recoveries"] for row in rows] == [1998, 1998, 1991]
    assert [round(row["observations_per_model_mean"], 3) for row in rows] == [
        413.230, 580.879, 1085.425
    ]
    assert all(
        row["monte_carlo_exact_recovery_rate"] >= 1 - row["familywise_error_budget"]
        for row in rows
    )
