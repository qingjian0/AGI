"""Train equally sized stopping heads and test unknown-depth termination."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.core import graph
from agi_ai.long_chain_next import StopHead, traverse
from agi_ai.pair_memory import read_pairs


def setup(seed):
    torch.manual_seed(seed)
    return F.normalize(torch.randn(256, 24), dim=-1)


def training(seed, embedding):
    torch.manual_seed(seed + 500)
    records = []
    for step in range(160):
        n = 48
        length = 1 + step % 12
        edges, nodes, kind = graph(n, length)
        pos = torch.randint(length, (n,))
        terminal = torch.arange(n) % 2 == 0
        pos = torch.where(terminal, length, pos)
        current = nodes[torch.arange(n), pos]
        prob = read_pairs(embedding, edges, embedding[current + kind*128], 128, 24)
        records.append((prob, current, terminal.float()))
    return records


def fit(seed, records, self_mass):
    torch.manual_seed(seed + 100)
    model = StopHead(self_mass)
    opt = torch.optim.Adam(model.parameters(), lr=.05)
    for prob, current, target in records:
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(model(prob, current), target).backward()
        opt.step()
    return model


def make_panel(seed, depth, case):
    torch.manual_seed(seed)
    edges, nodes, kind = graph(48, depth)
    q = nodes[:, -1] + 128 * kind
    idx = (edges[:, :, 0] == q[:, None]).long().argmax(1)
    if case == "cycle":
        edges[torch.arange(len(edges)), idx, 1] = nodes[:, 0]
    elif case == "missing":
        keep = torch.arange(edges.shape[1])[None, :] != idx[:, None]
        edges = edges[keep].reshape(len(edges), -1, 2)
    return edges, nodes, kind


def main():
    torch.set_num_threads(1)
    out = Path(__file__).parent
    rows = []
    for seed in (13, 29, 47):
        embedding = setup(seed)
        records = training(seed, embedding)
        heads = [fit(seed, records, flag) for flag in (True, False)]
        if seed == 13:
            np.savez_compressed(out / "weights_seed13.npz", embedding=embedding.numpy(),
                                **{f"{name}.{k}": v.detach().numpy()
                                   for name, model in zip(("self", "peak"), heads, strict=True)
                                   for k, v in model.state_dict().items()})
        for depth in (1, 7, 16, 32, 64, 96):
            for case in ("terminal", "cycle", "missing"):
                e, nodes, kind = make_panel(seed+10000+depth, depth, case)
                truth = nodes[:, -1] if case == "terminal" else torch.full_like(kind, -1)
                for name, model, guard in (("self", heads[0], False),
                                            ("peak", heads[1], False),
                                            ("self_guard", heads[0], True),
                                            ("exact", None, True)):
                    result, hops, reason = traverse(embedding, e, nodes[:, 0], kind, model,
                                                    guarded=guard)
                    correct = result == truth
                    if case == "terminal":
                        correct &= hops == depth
                    row = {"seed": seed, "depth": depth, "case": case, "arm": name,
                           "correct": int(correct.sum()), "n": len(truth),
                           "reasons": torch.bincount(reason, minlength=5).tolist(),
                           "mean_hops": float(hops.float().mean())}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    result = {"updates": 960, "rows": rows, "embedding": "random frozen, 6144 floats",
              "head_parameters": 2, "source_sha256": {
                  p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                  ("src/agi_ai/core.py", "src/agi_ai/pair_memory.py",
                   "src/agi_ai/long_chain_next.py")}}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
