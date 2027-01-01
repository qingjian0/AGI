"""Balanced same-byte-multiset causal code pairs; CPython labels offline."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.paired_semantics import PairedBehavior

LENGTH = 96
SEEN = tuple("abcdefgh")
UNSEEN = ("ab", "bc", "cd", "de", "ef", "fg", "gh", "ha")


def program(names, digits, template, op, cond_swap, assign_swap, branch_swap):
    a, b = names
    x, y = digits
    lhs, rhs = (b, a) if branch_swap else (a, b)
    c, d = (b, a) if cond_swap else (a, b)
    cond = f"{c}{op}{d}"
    lines = [f"{a}={x}\n", f"{b}={y}\n"]
    pre = "".join(lines[::-1] if assign_swap else lines)
    if template == 0:
        return pre + f"if {cond}:\n r={lhs}\nelse:\n r={rhs}\nout=r%2\n"
    if template == 1:
        return pre + f"r={rhs}\nif {cond}:\n r={lhs}\nout=r%2\n"
    if template == 2:
        return pre + f"r={lhs} if {cond} else {rhs}\nout=r%2\n"
    raise ValueError(template)


def execute(text):
    # Only generated closed-language programs; no external/user text evaluated.
    tree = ast.parse(text)
    allowed = (
        ast.Module,
        ast.Assign,
        ast.Name,
        ast.Store,
        ast.Load,
        ast.Constant,
        ast.If,
        ast.Compare,
        ast.Lt,
        ast.Gt,
        ast.BinOp,
        ast.Mod,
        ast.IfExp,
    )
    if len(text) > LENGTH or any(not isinstance(n, allowed) for n in ast.walk(tree)):
        raise ValueError("unexpected fixture")
    scope = {}
    exec(compile(tree, "<generated>", "exec"), {"__builtins__": {}}, scope)  # noqa: S102
    return scope["out"]


def panel(seed, n, names=SEEN, templates=(0, 1), exclude=()):
    rng = np.random.default_rng(seed)
    used = set(exclude)
    rows, ys = [], []
    while len(rows) < n * 2:
        nm = tuple(rng.choice(names, 2, replace=False))
        digits = (2 * int(rng.integers(5)), 2 * int(rng.integers(5)) + 1)
        if rng.integers(2):
            digits = digits[::-1]
        args = (
            nm,
            digits,
            int(rng.choice(templates)),
            str(rng.choice(("<", ">"))),
            bool(rng.integers(2)),
            bool(rng.integers(2)),
        )
        pair = [program(*args, bool(s)) for s in (0, 1)]
        if rng.integers(2):
            pair.reverse()
        if any(p in used for p in pair):
            continue
        labels = [execute(p) for p in pair]
        assert sorted(pair[0]) == sorted(pair[1]) and sorted(labels) == [0, 1]
        rows.extend(pair)
        ys.extend(labels)
        used.update(pair)
    x = np.full((len(rows), LENGTH), 128, dtype=np.int64)
    for i, text in enumerate(rows):
        x[i, : len(text)] = list(text.encode("ascii"))
    return torch.from_numpy(x), torch.tensor(ys, dtype=torch.float32), rows


def run(seed, steps, output):
    x, y, texts = panel(seed + 300, 3000)
    held = {
        name: panel(seed + 13000 + i, 512, names, templates, texts)
        for i, (name, names, templates) in enumerate(
            (
                ("same", SEEN, (0, 1)),
                ("renamed", UNSEEN, (0, 1)),
                ("new_template", SEEN, (2,)),
                ("joint", UNSEEN, (2,)),
            )
        )
    }
    gen = torch.Generator().manual_seed(seed + 400)
    batches = torch.randint(len(x) // 2, (steps, 24), generator=gen)
    results = []
    for ordered in (True, False):
        torch.manual_seed(seed)
        model = PairedBehavior(ordered)
        opt = torch.optim.Adam(model.parameters(), lr=0.002)
        for batch in batches:
            idx = (batch[:, None] * 2 + torch.arange(2)).flatten()
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        row = {
            "seed": seed,
            "ordered": ordered,
            "params": sum(p.numel() for p in model.parameters()),
            "steps": steps,
            "train_pairs": len(texts) // 2,
            "panels": {},
        }
        for name, (hx, hy, ht) in held.items():
            with torch.no_grad():
                z = torch.cat([model(chunk) for chunk in hx.split(128)])
            correct = z.ge(0).eq(hy.bool()).reshape(-1, 2)
            rank = z.reshape(-1, 2).argmax(1).eq(hy.reshape(-1, 2).argmax(1))
            row["panels"][name] = {
                "n": len(hy),
                "correct": int(correct.sum()),
                "pairs": len(correct),
                "both": int(correct.all(1).sum()),
                "pair_ranking": int(rank.sum()),
                "max_within_pair_diff": float(z.reshape(-1, 2).diff().abs().max()),
                "fixture_sha256": hashlib.sha256("\n".join(ht).encode()).hexdigest(),
            }
        if ordered and seed == 13:
            np.savez_compressed(
                output / "weights_seed13.npz",
                **{k: v.detach().numpy() for k, v in model.state_dict().items()},
            )
        results.append(row)
        print(row, flush=True)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    p.add_argument("--output", type=Path, default=Path("experiments/paired_semantics"))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    for seed in a.seeds:
        rows.extend(run(seed, a.steps, a.output))
        (a.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
