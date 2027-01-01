"""Bayesian budget allocation under a declared shared-polarity model.

An anchor is an observation of a distinct, independently resolved item in
the same source regime. It supplies source correctness, never a target label.
The model assumes stationary group polarity during an episode, known symmetric
private flip rates, independent errors conditional on group polarity, and
independent uniform target labels. No source independence is inferred.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def sigmoid(log_odds: Array) -> Array:
    return 1 / (1 + np.exp(-np.clip(log_odds, -700, 700)))


def target_probability(raw: Array, flipped: Array) -> Array:
    """P(true target=1), marginalizing unknown source orientation."""
    return raw * (1 - flipped) + (1 - raw) * flipped


def entropy(p: Array) -> Array:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def _validate_rate(p: float) -> None:
    if not 0 < p < 0.5:
        raise ValueError("private flip rate must be between zero and one half")


def information_gain(
    raw_log_odds: Array, flip_log_odds: Array, private_noise: float,
    anchor_noise: float,
) -> tuple[Array, Array]:
    """Expected target entropy reduction for one ballot or one anchor.

    Shapes: (..., groups, targets), (..., groups). Target ballots inform the
    raw local bit Z=Y xor C; anchors inform C of every target in that group.
    All target gains are marginal, not joint posterior confidence bounds.
    """
    _validate_rate(private_noise)
    _validate_rate(anchor_noise)
    raw = sigmoid(raw_log_odds)
    flip = sigmoid(flip_log_odds)[..., None]
    current = entropy(target_probability(raw, flip))
    dl = np.log((1 - private_noise) / private_noise)
    pos = private_noise + (1 - 2 * private_noise) * raw
    ballot = current - (
        pos * entropy(target_probability(sigmoid(raw_log_odds + dl), flip)) +
        (1 - pos) * entropy(target_probability(sigmoid(raw_log_odds - dl), flip))
    )
    da = np.log((1 - anchor_noise) / anchor_noise)
    mismatch = anchor_noise + (1 - 2 * anchor_noise) * flip
    anchor = current - (
        mismatch * entropy(target_probability(raw, sigmoid(flip_log_odds + da)[..., None])) +
        (1 - mismatch) * entropy(target_probability(raw, sigmoid(flip_log_odds - da)[..., None]))
    )
    return np.maximum(ballot, 0), np.maximum(anchor.sum(axis=-1), 0)


def choose(
    raw_log_odds: Array, flip_log_odds: Array, remaining: NDArray[np.int64],
    *, private_noise: float, anchor_noise: float, anchor_cost: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """For each world choose (group, target); target=-1 indicates an anchor.

    Greedy marginal entropy per cost, not globally optimal finite-horizon
    planning. Caller buys exactly the selected observation and updates odds.
    """
    if type(anchor_cost) is not int or anchor_cost < 1:
        raise ValueError("positive integral anchor cost required")
    if raw_log_odds.ndim != 3 or flip_log_odds.shape != raw_log_odds.shape[:2]:
        raise ValueError("expected worlds x groups x targets, worlds x groups")
    if remaining.shape != (raw_log_odds.shape[0],) or np.any(remaining < 1):
        raise ValueError("positive remaining budget required for every world")
    ballot, anchor = information_gain(raw_log_odds, flip_log_odds, private_noise, anchor_noise)
    worlds, _groups, targets = ballot.shape
    flat = ballot.reshape(worlds, -1)
    anchor = np.where(remaining[:, None] >= anchor_cost, anchor / anchor_cost, -1)
    i = np.argmax(flat, axis=1)
    g = np.argmax(anchor, axis=1)
    idx = np.arange(worlds)
    buy = anchor[idx, g] > flat[idx, i]
    return np.where(buy, g, i // targets), np.where(buy, -1, i % targets)
