"""Stress retained-pair retrieval with repeated, conflicting writes."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.pair_memory import read_pairs
from experiments.long_chain.run import load_model


def stream(n, length, seed):
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randint(12, (n, length), generator=generator)
    keys[:, :12] = torch.arange(12)
    values = torch.randint(12, (n, length), generator=generator)
    table = torch.zeros(n, 12, dtype=torch.long)
    for i in range(length):
        table.scatter_(1, keys[:, i:i + 1], values[:, i:i + 1])
    query = torch.randint(12, (n,), generator=generator)
    return torch.stack([keys, values], -1), query, table


def recent_read(e, pairs, h, strength):
    scores = (e[pairs[..., 0]] * h[:, None, :]).sum(-1) * 24
    position = torch.linspace(0, 1, pairs.size(1))
    weights = (scores + strength * position).softmax(-1)
    return weights.new_zeros(len(pairs), 12).scatter_add(1, pairs[..., 1], weights)


@torch.no_grad()
def run_panel(model, pairs, query, table):
    e = F.normalize(model.embedding.weight, dim=-1)
    state = model.encode(pairs)
    results = {}
    truth = query
    truths = {}
    for step in range(1, 33):
        truth = table.gather(1, truth[:, None]).flatten()
        if step in (1, 2, 8, 32):
            truths[step] = truth
    # Exact latest-write lookup is a separate, structural reference.
    q = query.clone()
    exact = {}
    for step in range(1, 33):
        matches = pairs[..., 0] == q[:, None]
        positions = torch.arange(pairs.size(1)).expand(len(q), -1)
        index = torch.where(matches, positions, -1).amax(1)
        q = pairs[torch.arange(len(q)), index, 1]
        if step in truths:
            exact[step] = int((q == truths[step]).sum())
    results["exact"] = exact
    h = e[query]
    latest = {}
    for step in range(1, 33):
        probabilities = read_pairs(e, pairs, h, 12, latest_only=True)
        h = probabilities @ e[:12]
        if step in truths:
            latest[step] = int((probabilities.argmax(-1) == truths[step]).sum())
    results["latest_mask"] = latest
    for strength in (None, 0, 8, 32, 64):
        if strength is None:
            scores = {step: int((model.lookup(state, query, step).argmax(-1) == y).sum())
                      for step, y in truths.items()}
        else:
            h = e[query]
            scores = {}
            for step in range(1, 33):
                probabilities = recent_read(e, pairs, h, strength)
                h = probabilities @ e[:12]
                if step in truths:
                    scores[step] = int((probabilities.argmax(-1) == truths[step]).sum())
        results["matrix" if strength is None else "recent_" + str(strength)] = scores
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/auto_writer/weights/auto.json")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--output", default="experiments/long_chain/overwrite.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.checkpoint).eval()
    rows = []
    for seed in range(args.seeds):
        for length in (24, 96, 384):
            pairs, q, table = stream(args.n, length, 270000 + 1000 * seed + length)
            rows.append({"seed": seed, "length": length, "n": args.n,
                         "correct": run_panel(model, pairs, q, table)})
    Path(args.output).write_text(json.dumps({"config": vars(args), "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
