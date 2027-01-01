"""Paired equal-cost episodes for source-regime anchor allocation."""
from __future__ import annotations

import json

import numpy as np

from agi_ai.anchor_budget import choose, information_gain, sigmoid, target_probability

SEEDS = (13, 29, 47, 71, 101)
WORLDS = 400
GROUPS, TARGETS = 8, 6
INITIAL, EXTRA = 3, 72
P = .12
PRIOR = .3
ARMS = ("repeat", "uniform", "adaptive_anchor", "mixed")


def run(seed, regime, cost):
    rng = np.random.default_rng(seed)
    shape = (WORLDS, GROUPS, TARGETS)
    truth = rng.integers(0, 2, shape, dtype=np.int8).astype(bool)
    polarity = rng.random(shape[:2]) < PRIOR
    # Stress: drift between anchor observations and target subgroups.
    deviation = rng.random(shape) < (.15 if regime == "local_drift" else 0.)
    raw = truth ^ polarity[..., None] ^ deviation
    ballots = raw[..., None] ^ (rng.random((*shape, INITIAL + EXTRA)) < P)
    anchors = polarity[..., None] ^ (rng.random((*shape[:2], EXTRA)) < P)
    if regime == "anchor_common":
        anchors ^= (rng.random(shape[:2]) < .15)[..., None]
    dl = np.log((1-P)/P)
    out = []
    for arm in ARMS:
        local = (2*ballots[..., :INITIAL].sum(axis=-1)-INITIAL) * dl
        flip = np.full(shape[:2], np.log(PRIOR/(1-PRIOR)))
        used = np.full(shape, INITIAL)
        used_a = np.zeros(shape[:2], dtype=int)
        left = np.full(WORLDS, EXTRA)
        for tick in range(EXTRA):
            w = np.flatnonzero(left)
            if not w.size:
                break
            if arm == "mixed":
                g, t = choose(local[w], flip[w], left[w],
                               private_noise=P, anchor_noise=P, anchor_cost=cost)
            else:
                ballot, anchor = information_gain(local[w], flip[w], P, P)
                i = ballot.reshape(len(w), -1).argmax(axis=1)
                g, t = i//TARGETS, i%TARGETS
                if arm != "repeat":
                    buy = left[w] >= cost
                    # Uniform fixed round robin versus adaptive entropy gain.
                    choice = (used_a[w].sum(axis=1)%GROUPS if arm == "uniform"
                              else anchor.argmax(axis=1))
                    g, t = np.where(buy, choice, g), np.where(buy, -1, t)
            buy = t == -1
            a, ga = w[buy], g[buy]
            observation = anchors[a, ga, used_a[a, ga]]
            flip[a, ga] += (2*observation.astype(int)-1)*dl
            used_a[a, ga] += 1
            left[a] -= cost
            b, gb, tb = w[~buy], g[~buy], t[~buy]
            observation = ballots[b, gb, tb, used[b, gb, tb]]
            local[b, gb, tb] += (2*observation.astype(int)-1)*dl
            used[b, gb, tb] += 1
            left[b] -= 1
        spent = used.sum(axis=(1,2)) + cost*used_a.sum(axis=1)
        assert np.all(spent == GROUPS*TARGETS*INITIAL+EXTRA)
        prob = target_probability(sigmoid(local), sigmoid(flip)[..., None])
        correct = (prob >= .5) == truth
        confidence = np.maximum(prob, 1-prob)
        row = {"seed": seed, "regime": regime, "cost": cost, "arm": arm, "worlds": WORLDS,
                   "budget": int(spent[0]), "decisions": int(np.prod(shape)),
                   "accuracy": float(correct.mean()), "anchors": float(used_a.sum(axis=1).mean()),
                   "brier": float(np.mean((prob-truth)**2))}
        for threshold in (.8,.9,.95,.99):
            accepted = confidence >= threshold
            wrong = accepted & ~correct
            row[str(threshold)] = {"accepted": int(accepted.sum()), "wrong": int(wrong.sum()),
                                       "wrong_worlds": int(wrong.any(axis=(1,2)).sum()),
                                       "all_accepted": int(accepted.all(axis=(1,2)).sum())}
        out.append(row)
    return out


if __name__ == "__main__":
    print(json.dumps([row for seed in SEEDS for regime in
                      ("stationary","local_drift","anchor_common") for cost in (4,8)
                      for row in run(seed, regime, cost)], indent=2, allow_nan=False))
