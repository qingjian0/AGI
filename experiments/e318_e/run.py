"""E318-E source-family holdout and silent-inversion controls.

This experiment is a protocol-level benchmark. It separates known-context
calibration from unseen-family abstention and verifies that unlabeled evidence
cannot orient a global silent inversion.
"""
from __future__ import annotations

import json
from itertools import product

from agi_ai.evidence_calibration import EvidenceCalibration
from agi_ai.source_context import ContextCalibration
from agi_ai.source_stability import (
    AnchorOutcome,
    DelayedAnchorDriftMonitor,
    PairwiseDependencyModel,
    ResolvedEvidenceEpisode,
)

CHANNELS = ("a", "b", "c")
VERSIONS = tuple((channel, "v1") for channel in CHANNELS)


def _episode(index: int, family: str, pattern: tuple[bool, ...]):
    return ResolvedEvidenceEpisode(
        episode_id=f"{family}-{index}",
        channel_ids=CHANNELS,
        correctness=pattern,
        query_family=family,
        target_verified=True,
        verification_id=f"independent-check-{family}-{index}",
        source_versions=VERSIONS,
    )


def run() -> dict:
    """Run deterministic protocol invariants and return a JSON-safe report."""
    patterns = tuple(product((False, True), repeat=len(CHANNELS)))
    training = tuple(
        _episode(i, family, patterns[i % len(patterns)])
        for family in ("alpha", "beta")
        for i in range(64)
    )
    pooled = EvidenceCalibration.fit(
        CHANNELS, tuple(item.correctness for item in training)
    )
    contextual = ContextCalibration.fit(CHANNELS, training, minimum=8)
    vote = (True, False, True)
    heldout_context = contextual.posterior(vote, "gamma", VERSIONS)
    known_context = contextual.posterior(vote, "alpha", VERSIONS)

    even = tuple(row for row in patterns if sum(row) % 2 == 0)
    odd = tuple(tuple(not bit for bit in row) for row in even)

    def fit_pair(rows):
        episodes = tuple(
            _episode(i, "parity", row) for i, row in enumerate(rows * 32)
        )
        return (
            PairwiseDependencyModel.fit(CHANNELS, episodes),
            EvidenceCalibration.fit(CHANNELS, rows * 32),
        )

    even_dependency, even_joint = fit_pair(even)
    odd_dependency, odd_joint = fit_pair(odd)
    even_posterior = even_joint.posterior((False, False, False))
    odd_posterior = odd_joint.posterior((False, False, False))

    monitor = DelayedAnchorDriftMonitor(
        0.74, sample_size=21, false_alarm_alpha=0.01
    )
    for index in range(21):
        monitor.submit(
            AnchorOutcome(
                episode_id=f"anchor-{index}",
                issued_tick=index + 1,
                verified_tick=index + 4,
                agreement=index < 10,
                anchor_id="independent-ground-truth",
                independently_grounded=True,
            )
        )
    before_reveal = monitor.advance(23)
    after_reveal = monitor.advance(24)

    return {
        "source_family_holdout": {
            "training_families": ["alpha", "beta"],
            "heldout_family": "gamma",
            "known_family_posterior": known_context,
            "heldout_family_posterior": heldout_context,
            "heldout_abstains": heldout_context is None,
            "pooled_posterior_on_same_vote": pooled.posterior(vote),
        },
        "silent_inversion": {
            "pairwise_models_equal": even_dependency == odd_dependency,
            "even_world_posterior": even_posterior,
            "odd_world_posterior": odd_posterior,
            "opposite_orientation": even_posterior > 0.5 > odd_posterior,
        },
        "delayed_anchor": {
            "decision_before_last_reveal": before_reveal is not None,
            "decision_tick": None if after_reveal is None else after_reveal.tick,
            "agreements": None if after_reveal is None else after_reveal.agreements,
            "p_value": None if after_reveal is None else after_reveal.p_value,
            "detected": None if after_reveal is None else after_reveal.detected,
        },
        "protocol": {
            "seeds": 1,
            "thresholds_frozen": True,
            "test_family_used_for_fit": False,
            "anchor_delay_ticks": 3,
            "note": (
                "Deterministic protocol controls, not a 10-seed performance "
                "promotion study or proof of real-world source independence."
            ),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
