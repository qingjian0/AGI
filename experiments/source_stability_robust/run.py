"""Matched context and hidden-shift synthetic evidence studies."""

import json
import random
from itertools import product

from agi_ai.evidence_calibration import EvidenceCalibration
from agi_ai.source_context import ContextCalibration
from agi_ai.source_stability import PairwiseDependencyModel, ResolvedEvidenceEpisode

CHANNELS = tuple("abcde")


def versions(version):
    return tuple((c, version) for c in CHANNELS)


def sample(rng, version):
    group = rng.random() < (0.8 if version == "v1" else 0.2)
    return (group, group, group, rng.random() < 0.75, rng.random() < 0.75)


def metrics(probs, truth, threshold=0.9):
    row = {"correct": 0, "wrong": 0, "abstain": 0, "n": len(truth), "brier": 0.0}
    for p, y in zip(probs, truth, strict=True):
        p = 0.5 if p is None else p
        row["brier"] += (p - y) ** 2
        if max(p, 1 - p) < threshold:
            row["abstain"] += 1
        else:
            row["correct" if (p >= 0.5) == y else "wrong"] += 1
    row["brier"] /= row["n"]
    return row


def run():
    rows = []
    for seed in range(10):
        rng = random.Random(seed)
        eps = []
        for i in range(600):
            v = "v1" if i < 300 else "v2"
            eps.append(
                ResolvedEvidenceEpisode(
                    str(i),
                    CHANNELS,
                    sample(rng, v),
                    "binary",
                    True,
                    "verified" + str(i),
                    versions(v),
                )
            )
        pooled = EvidenceCalibration.fit(CHANNELS, tuple(e.correctness for e in eps))
        context = ContextCalibration.fit(CHANNELS, eps)
        rng = random.Random(81000 + seed)
        truth = [rng.random() < 0.5 for _ in range(4096)]
        meta = ["v1" if rng.random() < 0.5 else "v2" for _ in truth]
        patterns = [sample(rng, v) for v in meta]
        for scenario in ("stable", "silent_inversion", "metadata_swapped", "unseen"):
            y = truth if scenario != "silent_inversion" else [not a for a in truth]
            available = (
                meta
                if scenario not in ("metadata_swapped", "unseen")
                else [
                    ("v2" if v == "v1" else "v1") if scenario == "metadata_swapped" else "v3"
                    for v in meta
                ]
            )
            votes = [tuple(t == a for a in p) for t, p in zip(truth, patterns, strict=True)]
            methods = {
                "pooled_joint": [pooled.posterior(v) for v in votes],
                "pooled_marginal": [pooled.posterior(v, independent=True) for v in votes],
                "context_joint": [
                    context.posterior(v, "binary", versions(m))
                    for v, m in zip(votes, available, strict=True)
                ],
                "context_marginal": [
                    context.posterior(v, "binary", versions(m), True)
                    for v, m in zip(votes, available, strict=True)
                ],
            }
            for method, prob in methods.items():
                rows.append(
                    {"seed": seed, "scenario": scenario, "method": method, **metrics(prob, y)}
                )
                if scenario == "stable":
                    order = sorted(
                        range(len(prob)), key=lambda i: max(prob[i], 1 - prob[i]), reverse=True
                    )
                    keep = set(order[:1024])
                    matched = [p if i in keep else None for i, p in enumerate(prob)]
                    hits = sum((prob[i] >= 0.5) == y[i] for i in keep)
                    rows.append(
                        {
                            "seed": seed,
                            "scenario": "matched25",
                            "method": method,
                            "correct": hits,
                            "wrong": 1024 - hits,
                            "abstain": len(y) - 1024,
                            "n": len(y),
                            "brier": metrics(matched, y)["brier"],
                        }
                    )

    channels = ("x", "y", "z")
    even = tuple(p for p in product((False, True), repeat=3) if sum(p) % 2 == 0)
    odd = tuple(tuple(not x for x in p) for p in even)

    def pair(p):
        episodes = tuple(
            ResolvedEvidenceEpisode(str(i), channels, v, "parity", True, "check" + str(i))
            for i, v in enumerate(p * 32)
        )
        return PairwiseDependencyModel.fit(channels, episodes), EvidenceCalibration.fit(
            channels, p * 32
        )

    pe, je = pair(even)
    po, jo = pair(odd)
    assert pe == po
    parity = {
        "correlations": [e.correlation for e in pe.edges],
        "even_posterior_000": je.posterior((False, False, False)),
        "odd_posterior_000": jo.posterior((False, False, False)),
        "marginal_even": je.posterior((False, False, False), independent=True),
        "marginal_odd": jo.posterior((False, False, False), independent=True),
    }
    return {
        "rows": rows,
        "parity": parity,
        "config": {"seed_count": 10, "calibration": 600, "test": 4096, "confidence": 0.9},
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
