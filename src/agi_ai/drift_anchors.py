"""Opt-in sequential source orientation filter with independently audited probes.

Four states describe source C and anchor mismatch D. Conventional anchors
measure C xor D; independently audited probes measure C. The rates,
transition hazards and independence are assumptions supplied by the caller.
"""
from __future__ import annotations

import numpy as np

C = np.array([0, 0, 1, 1], dtype=int)
D = np.array([0, 1, 0, 1], dtype=int)


def transition(source_hazard: float, anchor_hazard: float):
    if not (0 <= source_hazard <= .5 and 0 <= anchor_hazard <= .5):
        raise ValueError("hazards must be in [0, .5]")
    return (np.where(C[:, None] != C, source_hazard, 1-source_hazard)
            * np.where(D[:, None] != D, anchor_hazard, 1-anchor_hazard))


def initial(source_prior: float, anchor_prior: float):
    if not (0 <= source_prior <= 1 and 0 <= anchor_prior <= 1):
        raise ValueError("priors must be probabilities")
    return (np.where(C, source_prior, 1-source_prior)
            * np.where(D, anchor_prior, 1-anchor_prior))


def predict(posterior, kernel):
    """Return joint previous/current state masses for change detection."""
    return posterior[..., :, None] * kernel


def likelihood(audit: bool, noise: float):
    if not 0 < noise < .5:
        raise ValueError("noise must lie in (0, .5)")
    return noise + (1-2*noise) * (C if audit else C ^ D)


def update(joint, observed, audit: bool, noise: float):
    """Condition joint state on a reference mismatch observation."""
    positive = likelihood(audit, noise)
    weight = np.where(np.asarray(observed)[..., None], positive, 1-positive)
    mass = joint * weight[..., None, :]
    return mass / mass.sum(axis=(-1, -2), keepdims=True)


def source_probability(joint):
    return (joint * C).sum(axis=(-1, -2))


def change_probability(joint):
    return (joint * (C[:, None] != C)).sum(axis=(-1, -2))


def information_gain(joint, raw, audit: bool, noise: float):
    """Expected marginal target entropy reduction, not a joint guarantee."""
    from agi_ai.anchor_budget import entropy, target_probability

    r = source_probability(joint)[..., None]
    current = entropy(target_probability(raw, r))
    prob = (joint * likelihood(audit, noise)).sum(axis=(-1, -2))[..., None]
    p1 = source_probability(update(joint, True, audit, noise))[..., None]
    p0 = source_probability(update(joint, False, audit, noise))[..., None]
    return np.maximum((current - prob * entropy(target_probability(raw, p1))
                       - (1-prob) * entropy(target_probability(raw, p0))).sum(axis=-1), 0)
