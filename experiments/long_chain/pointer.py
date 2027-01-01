"""Compare compressed memory with explicit observed-pair attention."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from agi_ai.core import graph
from agi_ai.pair_memory import read_pairs
from experiments.long_chain.run import exact_check, load_model


def pointer_probs(embedding, edges, query, temperature):
    return read_pairs(embedding, edges, query, 128, temperature)


@torch.no_grad()
def measure(model, edges, nodes, kind, temperature):
    n = len(nodes)
    length = nodes.size(1) - 1
    e = F.normalize(model.embedding.weight, dim=-1)
    typed = e[torch.arange(128)[None, :] + 128 * kind[:, None]]
    state = model.encode(edges)
    current = nodes[:, 0]
    path = torch.ones(n, dtype=torch.bool)
    for step in range(length):
        if temperature is None:
            logits, _ = model.edge(state, current, kind)
        else:
            logits = pointer_probs(e, edges, e[current + 128 * kind], temperature)
        current = logits.argmax(-1)
        path &= current == nodes[:, step + 1]
    hard_end = current == nodes[:, -1]
    h = e[nodes[:, 0] + 128 * kind]
    for _ in range(length):
        if temperature is None:
            logits = 12 * h.unsqueeze(1).bmm(state).squeeze(1) @ e[:128].T
            probabilities = logits.softmax(-1)
        else:
            probabilities = pointer_probs(e, edges, h, temperature)
        h = probabilities.unsqueeze(1).bmm(typed).squeeze(1)
    return {"hard_endpoint": int(hard_end.sum()), "hard_path": int(path.sum()),
            "soft_endpoint": int((probabilities.argmax(-1) == nodes[:, -1]).sum()), "n": n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/auto_writer/weights/auto.json")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--output", default="experiments/long_chain/pointer.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.checkpoint).eval()
    start = perf_counter()
    rows = []
    for seed in range(args.seeds):
        torch.manual_seed(180000 + seed)
        for length in (3, 6, 12, 24, 48, 96):
            edges, nodes, kind = graph(args.n, length)
            exact_check(edges, nodes, kind)
            for temp in (None, 12, 24, 48):
                rows.append({"seed": seed, "length": length, "temperature": temp,
                             **measure(model, edges, nodes, kind, temp)})
    result = {"config": vars(args), "rows": rows, "seconds": perf_counter() - start}
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
