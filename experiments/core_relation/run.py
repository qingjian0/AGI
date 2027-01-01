"""Paired Core transfer: train one-hop lookup before multi-hop composition."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.core import evaluate, train
from agi_ai.core_relation import direct_relation, relation_logits, relation_loss


def episodes(generator, n, start, depth, count=8):
    # Raw symbol IDs, no labels encoding relation type; permutation cycles.
    ids = torch.rand(n, 128, generator=generator).argsort(1)[:, :count] + start
    target = ids.roll(-1, dims=1)
    pos = torch.randint(count, (n,), generator=generator)
    idx = torch.arange(n)
    order = torch.rand(n, count, generator=generator).argsort(1)
    pairs = torch.stack((ids.gather(1, order), target.gather(1, order)), 2)
    q = ids[idx, pos]
    y = ids[idx, (pos + depth) % count]
    return pairs, q, y


def update(model, datasets, depth, corrupt=False):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for pairs, q, y in datasets:
        opt.zero_grad()
        if corrupt:
            y = y.roll(1)
        relation_loss(model, pairs, q, y, depth).backward()
        opt.step()


@torch.no_grad()
def target_metrics(model, seed):
    res = {}
    for start in (0, 128):
        for depth in (1, 2, 4, 6):
            g = torch.Generator().manual_seed(80000 + seed * 10 + depth)
            pairs, q, y = episodes(g, 512, start, depth)
            z = relation_logits(model, pairs, q, depth)
            res[f"{start}_d{depth}"] = int((z.argmax(1) == y).sum())
            res[f"{start}_d{depth}_table"] = int(
                (direct_relation(pairs, q, depth) == y).sum()
            )
            res[f"{start}_d{depth}_nll"] = float(F.cross_entropy(z, y))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    p.add_argument("--width", type=int, default=24)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        # Single shared warm start retains exactly the production Core and
        # gives its existing byte/rule/graph heads a meaningful initial baseline.
        base = train(seed, 60, args.width, True)
        base_metrics = evaluate(base, seed)
        src_rng = torch.Generator().manual_seed(seed + 1000)
        dst_rng = torch.Generator().manual_seed(seed + 2000)
        source = [episodes(src_rng, 32, 0, 1) for _ in range(90)]
        target = [episodes(dst_rng, 32, 128, 2) for _ in range(120)]
        for arm in ("fresh", "related", "unrelated", "matched_target"):
            model = copy.deepcopy(base)
            if arm in ("related", "unrelated"):
                update(model, source, 1, corrupt=arm == "unrelated")
            before = target_metrics(model, seed)
            update(model, target[: 120 if arm == "matched_target" else 30], 2)
            row = {
                "seed": seed,
                "arm": arm,
                "params": sum(v.numel() for v in model.parameters()),
                "state_bytes": 4 * args.width**2,
                "warm_updates": 60,
                "new_updates": 120 if arm != "fresh" else 30,
                "before": before,
                "after": target_metrics(model, seed),
                "old_before": base_metrics,
                "old_after": evaluate(model, seed),
            }
            rows.append(row)
            print(
                seed,
                arm,
                row["after"]["128_d2"],
                row["after"]["128_d4"],
                row["old_after"]["bpb"],
                flush=True,
            )
            if seed == args.seeds[0] and arm in ("related", "matched_target"):
                np.savez_compressed(
                    args.output / f"{arm}_weights.npz",
                    **{
                        k: v.detach().cpu().numpy()
                        for k, v in model.state_dict().items()
                    },
                )
    (args.output / "results.json").write_text(
        json.dumps(
            {
                "source_head": "7e6f416328bcaf1d7cbb23b0ec088502a12596fd",
                "seeds": args.seeds,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
