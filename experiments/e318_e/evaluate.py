"""Multi-seed E318-E holdout, matched-coverage, and anchor-stream study."""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from itertools import product

from agi_ai.evidence_calibration import EvidenceCalibration
from agi_ai.numeric_cognition import (
    Candidate,
    Evidence,
    Mapping,
    Observation,
    Query,
    select_mapping,
)
from agi_ai.source_context import ContextCalibration
from agi_ai.source_stability import (
    AnchorOutcome,
    DelayedAnchorDriftMonitor,
    PairwiseDependencyModel,
    ResolvedEvidenceEpisode,
    select_mapping_with_dependency_guard,
)

CHANNELS = ("a", "b", "c")
VERSIONS = tuple((channel, "v1") for channel in CHANNELS)
METHODS = (
    "pooled_joint",
    "pooled_marginal",
    "context_joint",
    "context_marginal",
)
SEED_COUNT = 10
TARGET_COVERAGE = 0.25
ANCHOR_SAMPLE_SIZES = (15, 21, 31)
ANCHOR_DELAYS = (0, 3, 7)
T_CRITICAL_DF9_95 = 2.2621571627409915
_FIRST_MAPPING = Mapping(b"ab", (0, 1))
_SECOND_MAPPING = Mapping(b"ab", (1, 0))
_CANDIDATES = (
    Candidate(_FIRST_MAPPING, support=1, observations=1),
    Candidate(_SECOND_MAPPING, support=1, observations=1),
)
_DISCRIMINATING_QUERY = Query("+", ord("a"), ord("a"), 0)
_FIRST_ANSWER = Observation(_DISCRIMINATING_QUERY, ord("a"), 0)
_SECOND_ANSWER = Observation(_DISCRIMINATING_QUERY, ord("b"), 1)


def _pattern(rng: random.Random, family: str) -> tuple[bool, bool, bool]:
    """Sample correctness patterns from distinct source-dependency families."""
    if family == "alpha":
        shared = rng.random() < 0.80
        return shared, shared, rng.random() < 0.75
    if family == "beta":
        shared = rng.random() < 0.70
        return rng.random() < 0.80, shared, shared
    if family == "gamma":
        left, middle = rng.choice((False, True)), rng.choice((False, True))
        parity = left ^ middle
        return left, middle, parity if rng.random() < 0.92 else not parity
    raise ValueError(f"unknown source family: {family}")


def _episodes(
    seed: int, family: str, count: int, split: str
) -> tuple[ResolvedEvidenceEpisode, ...]:
    rng = random.Random((seed + 1) * 100_003 + sum(map(ord, split + family)))
    return tuple(
        ResolvedEvidenceEpisode(
            episode_id=f"{split}-{seed}-{family}-{index}",
            channel_ids=CHANNELS,
            correctness=_pattern(rng, family),
            query_family=family,
            target_verified=True,
            verification_id=f"verified-{split}-{seed}-{family}-{index}",
            source_versions=VERSIONS,
        )
        for index in range(count)
    )


def _records(episodes, seed: int, split: str):
    rng = random.Random((seed + 1) * 200_003 + sum(map(ord, split)))
    records = []
    for episode in episodes:
        target = bool(rng.getrandbits(1))
        votes = (
            episode.correctness
            if target
            else tuple(not value for value in episode.correctness)
        )
        records.append((episode.query_family, votes, target, episode.episode_id))
    return records


def _tie_key(identity: str) -> int:
    """Stable, label-free tie breaker for equal confidence scores."""
    digest = hashlib.blake2b(identity.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _posterior_map(record, pooled, contextual):
    family, votes, _target, _identity = record
    return {
        "pooled_joint": pooled.posterior(votes),
        "pooled_marginal": pooled.posterior(votes, independent=True),
        "context_joint": contextual.posterior(family=family, versions=VERSIONS, votes=votes),
        "context_marginal": contextual.posterior(
            family=family, versions=VERSIONS, votes=votes, independent=True
        ),
    }


def _confidence(probability):
    return None if probability is None else max(probability, 1.0 - probability)


def _select_threshold(records, probabilities, target_coverage=TARGET_COVERAGE):
    ranked = [
        (score, _tie_key(record[3]))
        for record, probability in zip(records, probabilities, strict=True)
        if (score := _confidence(probability)) is not None
    ]
    ranked.sort(key=lambda item: (-item[0], item[1]))
    if not ranked:
        return {"cutoff": 1.0, "tie_key_cutoff": -1}, 0.0

    keep = max(1, min(len(ranked), int(target_coverage * len(ranked) + 0.999999)))
    cutoff = ranked[keep - 1][0]
    strictly_above = sum(score > cutoff for score, _tie_key in ranked)
    ties_to_keep = keep - strictly_above
    tied_keys = sorted(tie_key for score, tie_key in ranked if score == cutoff)
    tie_key_cutoff = tied_keys[ties_to_keep - 1] if ties_to_keep else -1
    threshold = {"cutoff": cutoff, "tie_key_cutoff": tie_key_cutoff}
    achieved = sum(
        _accepted(record, probability, threshold)
        for record, probability in zip(records, probabilities, strict=True)
    ) / len(records)
    return threshold, achieved


def _accepted(record, probability, threshold):
    score = _confidence(probability)
    if score is None:
        return False
    if score > threshold["cutoff"]:
        return True
    return (
        score == threshold["cutoff"]
        and _tie_key(record[3]) <= threshold["tie_key_cutoff"]
    )


def _measure(records, probabilities, threshold):
    correct = wrong = abstain = 0
    for record, probability in zip(records, probabilities, strict=True):
        target = record[2]
        if not _accepted(record, probability, threshold):
            abstain += 1
        elif (probability >= 0.5) == target:
            correct += 1
        else:
            wrong += 1
    total = len(records)
    accepted = correct + wrong
    return {
        "n": total,
        "correct": correct,
        "wrong": wrong,
        "abstain": abstain,
        "coverage": accepted / total if total else 0.0,
        "wrong_accepted_rate": wrong / accepted if accepted else 0.0,
    }


def _seed_mean_ci(values):
    """Student-t 95% interval over independent seed-level measurements."""
    if not values:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n_seeds": 0}
    mean = statistics.mean(values)
    if len(values) < 2:
        return {"mean": mean, "ci95_low": None, "ci95_high": None, "n_seeds": len(values)}
    margin = T_CRITICAL_DF9_95 * statistics.stdev(values) / len(values) ** 0.5
    return {
        "mean": mean,
        "ci95_low": max(0.0, mean - margin),
        "ci95_high": min(1.0, mean + margin),
        "n_seeds": len(values),
    }


def _aggregate(rows, family_key):
    output = {}
    for method in METHODS:
        selected = [row[family_key][method] for row in rows]
        n = sum(item["n"] for item in selected)
        correct = sum(item["correct"] for item in selected)
        wrong = sum(item["wrong"] for item in selected)
        abstain = sum(item["abstain"] for item in selected)
        accepted = correct + wrong
        output[method] = {
            "n": n,
            "correct": correct,
            "wrong": wrong,
            "abstain": abstain,
            "coverage": accepted / n if n else 0.0,
            "wrong_accepted_rate": wrong / accepted if accepted else 0.0,
            "seed_ci95": {
                "coverage": _seed_mean_ci([
                    row[family_key][method]["coverage"] for row in rows
                ]),
                "wrong_accepted_rate": _seed_mean_ci([
                    row[family_key][method]["wrong_accepted_rate"]
                    for row in rows
                    if row[family_key][method]["correct"]
                    + row[family_key][method]["wrong"] > 0
                ]),
            },
        }
    return output


def _selector_measure(records, dependency_models=None, *, guarded=False, unanimous=False):
    correct = wrong = abstain = 0
    dependency_models = dependency_models or {}
    for family, votes, target, _identity in records:
        evidence = tuple(
            Evidence(channel, _FIRST_ANSWER if vote else _SECOND_ANSWER)
            for channel, vote in zip(CHANNELS, votes, strict=True)
        )
        if guarded:
            model = dependency_models.get(family)
            selected = (
                None
                if model is None
                else select_mapping_with_dependency_guard(
                    _CANDIDATES,
                    evidence,
                    model,
                    dependence_threshold=0.25,
                    min_groups=2,
                    min_margin=1,
                ).mapping
            )
        elif unanimous:
            selected = select_mapping(
                _CANDIDATES, evidence, min_groups=3, min_margin=3
            ).mapping
        else:
            selected = select_mapping(
                _CANDIDATES, evidence, min_groups=2, min_margin=1
            ).mapping

        if selected is None:
            abstain += 1
        elif (selected == _FIRST_MAPPING) == target:
            correct += 1
        else:
            wrong += 1

    total = len(records)
    accepted = correct + wrong
    return {
        "n": total,
        "correct": correct,
        "wrong": wrong,
        "abstain": abstain,
        "coverage": accepted / total if total else 0.0,
        "wrong_accepted_rate": wrong / accepted if accepted else 0.0,
    }


def _aggregate_selectors(rows, family_key):
    output = {}
    for method in (
        "e317_supplied_groups",
        "e317_unanimous",
        "e318d_context_guard",
        "always_abstain",
    ):
        selected = [row["selector_methods"][method][family_key] for row in rows]
        n = sum(item["n"] for item in selected)
        correct = sum(item["correct"] for item in selected)
        wrong = sum(item["wrong"] for item in selected)
        abstain = sum(item["abstain"] for item in selected)
        accepted = correct + wrong
        output[method] = {
            "n": n,
            "correct": correct,
            "wrong": wrong,
            "abstain": abstain,
            "coverage": accepted / n if n else 0.0,
            "wrong_accepted_rate": wrong / accepted if accepted else 0.0,
            "seed_ci95": {
                "coverage": _seed_mean_ci([
                    row["selector_methods"][method][family_key]["coverage"]
                    for row in rows
                ]),
                "wrong_accepted_rate": _seed_mean_ci([
                    row["selector_methods"][method][family_key]["wrong_accepted_rate"]
                    for row in rows
                    if row["selector_methods"][method][family_key]["correct"]
                    + row["selector_methods"][method][family_key]["wrong"] > 0
                ]),
            },
        }
    return output


def _anchor_streams(
    seed: int,
    mode: str,
    count: int = 100,
    *,
    sample_size: int = 21,
    delay_ticks: int = 3,
):
    rng = random.Random((seed + 1) * 900_001 + (0 if mode == "stable" else 1))
    probability = 0.74 if mode == "stable" else 0.26
    detections = 0
    delays = []
    for stream in range(count):
        monitor = DelayedAnchorDriftMonitor(
            0.74, sample_size=sample_size, false_alarm_alpha=0.01
        )
        for index in range(sample_size):
            monitor.submit(
                AnchorOutcome(
                    episode_id=f"{mode}-{seed}-{stream}-{index}",
                    issued_tick=index + 1,
                    verified_tick=index + 1 + delay_ticks,
                    agreement=rng.random() < probability,
                    anchor_id=f"independent-anchor-{stream}",
                    independently_grounded=True,
                )
            )
        decision_tick = sample_size + delay_ticks
        assert monitor.advance(decision_tick - 1) is None
        decision = monitor.advance(decision_tick)
        if decision is not None and decision.detected:
            detections += 1
            delays.append(decision.tick)
    return {
        "streams": count,
        "detections": detections,
        "rate": detections / count,
        "mean_decision_tick": sum(delays) / len(delays) if delays else None,
        "sample_size": sample_size,
        "delay_ticks": delay_ticks,
        "expected_decision_tick": sample_size + delay_ticks,
    }


def _anchor_parameter_sweep(seed: int, count: int = 100):
    """Run stable and shifted anchor streams across declared budget/delay cells."""
    results = {}
    for sample_size in ANCHOR_SAMPLE_SIZES:
        for delay_ticks in ANCHOR_DELAYS:
            cell = {}
            for mode in ("stable", "shifted"):
                cell[mode] = _anchor_streams(
                    seed,
                    mode,
                    count,
                    sample_size=sample_size,
                    delay_ticks=delay_ticks,
                )
            results[f"n{sample_size}_delay{delay_ticks}"] = cell
    return results


def _aggregate_anchor_sweep(per_seed):
    summary = []
    for sample_size in ANCHOR_SAMPLE_SIZES:
        for delay_ticks in ANCHOR_DELAYS:
            cell = {
                "sample_size": sample_size,
                "delay_ticks": delay_ticks,
            }
            key = f"n{sample_size}_delay{delay_ticks}"
            for mode in ("stable", "shifted"):
                streams = sum(
                    seed[key][mode]["streams"] for seed in per_seed
                )
                detections = sum(
                    seed[key][mode]["detections"] for seed in per_seed
                )
                cell[mode] = {
                    "streams": streams,
                    "detections": detections,
                    "rate": detections / streams if streams else 0.0,
                    "seed_ci95": _seed_mean_ci([
                        seed[key][mode]["rate"] for seed in per_seed
                    ]),
                    "decision_tick": sample_size + delay_ticks,
                }
            summary.append(cell)
    return summary


def _silent_inversion():
    channels = CHANNELS
    patterns = tuple(product((False, True), repeat=3))
    even = tuple(row for row in patterns if sum(row) % 2 == 0)
    odd = tuple(tuple(not bit for bit in row) for row in even)

    def fit(rows):
        episodes = tuple(
            ResolvedEvidenceEpisode(
                episode_id=f"parity-{index}",
                channel_ids=channels,
                correctness=row,
                query_family="parity",
                target_verified=True,
                verification_id=f"parity-check-{index}",
            )
            for index, row in enumerate(rows * 16)
        )
        return (
            PairwiseDependencyModel.fit(channels, episodes),
            EvidenceCalibration.fit(channels, rows * 16),
        )

    even_pairwise, even_joint = fit(even)
    odd_pairwise, odd_joint = fit(odd)
    p_even = even_joint.posterior((False, False, False))
    p_odd = odd_joint.posterior((False, False, False))
    return {
        "pairwise_models_equal": even_pairwise == odd_pairwise,
        "even_joint_posterior": p_even,
        "odd_joint_posterior": p_odd,
        "opposite_orientation": p_even > 0.5 > p_odd,
    }


def run() -> dict:
    """Run 10-seed holdout and prospective threshold evaluation."""
    started = time.perf_counter()
    per_seed = []
    anchor_totals = {
        "stable": {"streams": 0, "detections": 0},
        "shifted": {"streams": 0, "detections": 0},
    }
    anchor_per_seed = []
    anchor_sweep_per_seed = []

    for seed in range(SEED_COUNT):
        training = (
            _episodes(seed, "alpha", 128, "train")
            + _episodes(seed, "beta", 128, "train")
        )
        pooled = EvidenceCalibration.fit(
            CHANNELS, tuple(item.correctness for item in training)
        )
        contextual = ContextCalibration.fit(CHANNELS, training, minimum=16)
        dependency_models = {
            family: PairwiseDependencyModel.fit(
                CHANNELS,
                tuple(item for item in training if item.query_family == family),
            )
            for family in ("alpha", "beta")
        }

        validation_episodes = (
            _episodes(seed, "alpha", 128, "validation")
            + _episodes(seed, "beta", 128, "validation")
        )
        validation_records = _records(validation_episodes, seed, "validation")
        validation_probabilities = [
            _posterior_map(record, pooled, contextual)
            for record in validation_records
        ]
        thresholds = {}
        validation_coverage = {}
        for method in METHODS:
            probabilities = [item[method] for item in validation_probabilities]
            thresholds[method], validation_coverage[method] = _select_threshold(
                validation_records, probabilities
            )

        seen_episodes = (
            _episodes(seed, "alpha", 128, "test-seen")
            + _episodes(seed, "beta", 128, "test-seen")
        )
        heldout_episodes = _episodes(seed, "gamma", 256, "test-heldout")
        seen_records = _records(seen_episodes, seed, "test-seen")
        heldout_records = _records(heldout_episodes, seed, "test-heldout")
        seen_probabilities = [
            _posterior_map(record, pooled, contextual) for record in seen_records
        ]
        heldout_probabilities = [
            _posterior_map(record, pooled, contextual) for record in heldout_records
        ]

        measured = {"seen_families": {}, "heldout_family": {}}
        for method in METHODS:
            measured["seen_families"][method] = _measure(
                seen_records,
                [item[method] for item in seen_probabilities],
                thresholds[method],
            )
            measured["heldout_family"][method] = _measure(
                heldout_records,
                [item[method] for item in heldout_probabilities],
                thresholds[method],
            )

        selector_methods = {
            "e317_supplied_groups": {
                "seen_families": _selector_measure(seen_records),
                "heldout_family": _selector_measure(heldout_records),
            },
            "e317_unanimous": {
                "seen_families": _selector_measure(seen_records, unanimous=True),
                "heldout_family": _selector_measure(heldout_records, unanimous=True),
            },
            "e318d_context_guard": {
                "seen_families": _selector_measure(
                    seen_records, dependency_models, guarded=True
                ),
                "heldout_family": _selector_measure(
                    heldout_records, dependency_models, guarded=True
                ),
            },
            "always_abstain": {
                "seen_families": _selector_measure((), guarded=True),
                "heldout_family": _selector_measure((), guarded=True),
            },
        }
        for scope in ("seen_families", "heldout_family"):
            if selector_methods["always_abstain"][scope]["n"] == 0:
                total = len(seen_records) if scope == "seen_families" else len(heldout_records)
                selector_methods["always_abstain"][scope] = {
                    "n": total,
                    "correct": 0,
                    "wrong": 0,
                    "abstain": total,
                    "coverage": 0.0,
                    "wrong_accepted_rate": 0.0,
                }

        per_seed.append({
            "seed": seed,
            "thresholds_frozen_from_validation": thresholds,
            "validation_coverage": validation_coverage,
            "selector_methods": selector_methods,
            **measured,
        })

        seed_anchor = {}
        for mode, key in (("stable", "stable"), ("shifted", "shifted")):
            outcome = _anchor_streams(seed, mode)
            seed_anchor[key] = outcome
            anchor_totals[key]["streams"] += outcome["streams"]
            anchor_totals[key]["detections"] += outcome["detections"]
        anchor_per_seed.append(seed_anchor)
        anchor_sweep_per_seed.append(_anchor_parameter_sweep(seed))

    for key, value in anchor_totals.items():
        value["rate"] = value["detections"] / value["streams"]
        value["seed_ci95"] = _seed_mean_ci([
            row[key]["rate"] for row in anchor_per_seed
        ])

    return {
        "config": {
            "seed_count": SEED_COUNT,
            "train_episodes_per_family_seed": 128,
            "validation_episodes_per_family_seed": 128,
            "test_episodes_per_seen_family_seed": 128,
            "heldout_episodes_per_seed": 256,
            "target_validation_coverage": TARGET_COVERAGE,
            "anchor_streams_per_seed_per_mode": 100,
            "anchor_sweep_sample_sizes": list(ANCHOR_SAMPLE_SIZES),
            "anchor_sweep_delays": list(ANCHOR_DELAYS),
            "anchor_sweep_streams_per_seed_per_mode_cell": 100,
            "thresholds_fitted_before_test": True,
            "heldout_family_used_for_training_or_thresholds": False,
        },
        "summary": {
            "seen_families": _aggregate(per_seed, "seen_families"),
            "heldout_family": _aggregate(per_seed, "heldout_family"),
            "selector_comparison": {
                "seen_families": _aggregate_selectors(per_seed, "seen_families"),
                "heldout_family": _aggregate_selectors(per_seed, "heldout_family"),
            },
            "anchor_streams": anchor_totals,
            "anchor_sweep": _aggregate_anchor_sweep(anchor_sweep_per_seed),
            "silent_inversion": _silent_inversion(),
            "runtime_seconds": time.perf_counter() - started,
        },
        "per_seed": per_seed,
        "anchor_per_seed": anchor_per_seed,
        "anchor_sweep_per_seed": anchor_sweep_per_seed,
        "interpretation": (
            "Synthetic protocol benchmark only. Context models abstain on an "
            "unseen family by construction; pooled methods are distribution-"
            "shift comparators. Prospective thresholds come from a separate "
            "validation split, not test labels. Anchor results assume truly "
            "independent and stationary ground truth."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
