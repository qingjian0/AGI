"""Paired hidden-change experiment; no boundary labels during training/inference."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from agi_ai.latent_switch import Adam, FlatModel, SegmentModel

PAIRS = list(itertools.combinations(range(4), 2))
TRIPLES = list(itertools.combinations(range(4), 3))
TRAIN = [(p, op) for p in PAIRS if 0 in p for op in ("xor", "and", "or")]
HELD = [(p, op) for p in PAIRS if 0 not in p for op in ("xor", "and", "or")]
TRIPLE = [(p, "xor") for p in TRIPLES]
BROAD = TRAIN + HELD + TRIPLE


def truth_table(catalog):
    states = (np.arange(16)[:, None] >> np.arange(4)) & 1
    ops = {"xor": np.logical_xor.reduce, "and": np.logical_and.reduce, "or": np.logical_or.reduce}
    return np.stack([ops[op](states[:, p], axis=1) for p, op in catalog]).astype(int)


def bits(ids):
    return ((ids[..., None] >> np.arange(4)) & 1).astype(float)


def episodes(rng, n, catalog, mode="mixed", noise=0.05):
    tbl = truth_table(catalog)
    # Query unseen among support; one-bit neighbor excluded too.
    q = rng.integers(16, size=n)
    flip = q ^ (1 << rng.integers(4, size=n))
    support = np.argsort(
        rng.random((n, 16))
        + 2 * ((np.arange(16) == q[:, None]) | (np.arange(16) == flip[:, None])),
        axis=1,
    )[:, :12]
    final = rng.integers(len(tbl), size=n)
    old = rng.integers(len(tbl), size=n)
    cut = rng.integers(1, 12, size=n)
    if mode == "mixed":
        cut[rng.random(n) < 0.5] = 0
    elif mode == "stationary":
        cut[:] = 0
    labels = tbl[np.where(np.arange(12) < cut[:, None], old[:, None], final[:, None]), support]
    labels ^= (rng.random(labels.shape) < noise).astype(int)
    r = np.concatenate([bits(support), labels[..., None]], -1)
    return r, bits(q), tbl[final, q], bits(flip), tbl[final, flip], cut


def analytic(records, query, catalog, policy, noise=0.05):
    tbl = truth_table(catalog)
    ids = (records[..., :4] * (1 << np.arange(4))).sum(-1).astype(int)
    q = (query * (1 << np.arange(4))).sum(-1).astype(int)
    match = tbl[:, ids].transpose(1, 2, 0) == records[..., 4, None]
    ll = np.log(np.where(match, 1 - noise, noise))
    cum = np.concatenate([np.zeros_like(ll[:, :1]), np.cumsum(ll, 1)], 1)
    candidates = tbl[:, q].T
    # Uniform rule prior independently before and after cut, with stationary probability .5.
    cut_prior = np.full(12, 0.5 / 11)
    cut_prior[0] = 0.5
    if policy == "nochange":
        w = np.exp(cum[:, -1])
        return (w * candidates).sum(1) / w.sum(1), None
    if policy == "recent4":
        w = np.exp(cum[:, -1] - cum[:, -5])
        return (w * candidates).sum(1) / w.sum(1), None
    pre = np.exp(cum[:, :12]).mean(2)
    post = np.exp(cum[:, -1, None] - cum[:, :12])
    joint = post * pre[:, :, None] * cut_prior[None, :, None]
    cut_p = joint.sum(2) / joint.sum((1, 2))[:, None]
    return (joint * candidates[:, None, :]).sum((1, 2)) / joint.sum((1, 2)), cut_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--output", type=Path, default=Path("experiments/latent_switch"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    weights = {}
    for seed in (13, 29, 47):
        models = {"flat": FlatModel(seed), "segment": SegmentModel(seed)}
        optim = {name: Adam(m.params) for name, m in models.items()}
        rng = np.random.default_rng(seed + 200)
        for _ in range(args.steps):
            r, q, y, *_ = episodes(rng, 64, TRAIN)
            for name, m in models.items():
                optim[name].step(m.params, m.gradients(r, q, y))
        for name, m in models.items():
            if seed == 13:
                weights.update({f"{name}_{i}": x for i, x in enumerate(m.params)})
        for split, cat in [("seen", TRAIN), ("held_pair", HELD), ("held_triple", TRIPLE)]:
            for mode in ("stationary", "switching"):
                r, q, y, q2, y2, cut = episodes(
                    np.random.default_rng(seed + 10000 + 100 * len(cat) + (mode == "switching")),
                    args.n,
                    cat,
                    mode,
                )
                for name in ("flat", "segment", "nochange", "recent4", "latent_posterior"):
                    if name in models:
                        p, g = models[name].predict(r, q)
                        p2, _ = models[name].predict(r, q2)
                    else:
                        p, g = analytic(r, q, BROAD, name)
                        p2, _ = analytic(r, q2, BROAD, name)
                    ok = (p >= 0.5) == y
                    both = ok & ((p2 >= 0.5) == y2)
                    changed = y != y2
                    rows.append(
                        {
                            "seed": seed,
                            "split": split,
                            "mode": mode,
                            "name": name,
                            "n": args.n,
                            "hits": int(ok.sum()),
                            "pair_hits": int(both.sum()),
                            "changed_n": int(changed.sum()),
                            "changed_hits": int((both & changed).sum()),
                            "cut_mae": None
                            if g is None
                            else float(np.abs(g.argmax(1) - cut).mean()),
                            "brier": float(((p - y) ** 2).mean()),
                        }
                    )
        print(seed, flush=True)
    (args.output / "results.json").write_text(
        json.dumps(
            {
                "config": vars(args) | {"output": str(args.output)},
                "params": {k: sum(x.size for x in m.params) for k, m in models.items()},
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    np.savez_compressed(args.output / "weights_seed13.npz", **weights)


if __name__ == "__main__":
    main()
