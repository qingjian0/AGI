"""Generated, safe fixed-subset Python semantic tests; labels offline by CPython."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.semantic_code import ByteBehavior

LEN = 96
TRAIN_NAMES = tuple("abcdefgh")
HELD_NAMES = ("aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh")


def code(names, x, y, template, op, swap):
    a, b = names
    lhs, rhs = (b, a) if swap else (a, b)
    cond = f"{a}{op}{b}"
    pre = f"{a}={x}\n{b}={y}\n"
    if template == 0:
        return pre + f"if {cond}:\n r={lhs}\nelse:\n r={rhs}\nout=r%2\n"
    if template == 1:
        return pre + f"r={rhs}\nif {cond}:\n r={lhs}\nout=r%2\n"
    if template == 2:
        return pre + f"r={lhs} if {cond} else {rhs}\nout=r%2\n"
    raise ValueError(template)


def execute(source):
    # ONLY generated fixed-subset source from code(), no user text.
    if len(source) > LEN:
        raise ValueError("invalid program length")
    tree = ast.parse(source)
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
    if any(not isinstance(node, allowed) for node in ast.walk(tree)):
        raise ValueError("outside fixed branch subset")
    scope = {}
    exec(compile(tree, "<generated>", "exec"), {"__builtins__": {}}, scope)  # noqa: S102
    return scope["out"]


def panel(seed, n, held_template=False, held_names=False, intervention=False):
    rng = np.random.default_rng(seed)
    codes, labels = [], []
    nameset = HELD_NAMES if held_names else TRAIN_NAMES
    for _ in range(n):
        names = tuple(rng.choice(nameset, size=2, replace=False))
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        # Numeric pairs may recur; exact code strings are filtered at evaluation.
        # Same digit alphabet, never use labels to generate intervention.
        template = 2 if held_template else int(rng.integers(0, 2))
        op = ("<", ">")[int(rng.integers(0, 2))]
        swap = bool(rng.integers(0, 2))
        p = code(names, x, y, template, op, swap)
        q = code(names, (x + 1) % 10, y, template, op, swap)
        codes.append(p)
        labels.append(execute(p))
        if intervention:
            codes.append(q)
            labels.append(execute(q))
    ids = torch.full((len(codes), LEN), 128, dtype=torch.long)
    for i, s in enumerate(codes):
        assert len(s) <= LEN
        ids[i, : len(s)] = torch.tensor(list(s.encode("ascii")))
    return ids, torch.tensor(labels, dtype=torch.float32), codes


def score(model, x, y):
    with torch.no_grad():
        pred = model(x).ge(0).long()
    return pred.eq(y.long())


def run(seed, steps, ntest, output):
    # Independent generated training pool and held panels; exact program dedup.
    trainx, trainy, traincodes = panel(1000 + seed, 6000)
    trainset = set(traincodes)
    panels = {}
    for name, held_template, held_names in (
        ("same_family", False, False),
        ("renamed", False, True),
        ("ternary", True, False),
        ("joint", True, True),
    ):
        x, y, codes = panel(90000 + seed, ntest, held_template, held_names, True)
        keep = [
            i
            for i in range(0, len(codes), 2)
            if codes[i] not in trainset and codes[i + 1] not in trainset
        ]
        idx = [i + j for i in keep for j in (0, 1)]
        panels[name] = x[idx], y[idx], [codes[k] for k in idx]
    g = torch.Generator().manual_seed(1234 + seed)
    batches = torch.randint(len(trainy), (steps, 64), generator=g)
    results = []
    for ordered in (True, False):
        torch.manual_seed(seed)
        model = ByteBehavior(ordered=ordered)
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        for batch in batches:
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                model(trainx[batch]), trainy[batch]
            ).backward()
            opt.step()
        row = {
            "seed": seed,
            "ordered": ordered,
            "params": sum(p.numel() for p in model.parameters()),
            "steps": steps,
            "panels": {},
        }
        for name, (x, y, texts) in panels.items():
            ok = score(model, x, y).reshape(-1, 2)
            changed = y.reshape(-1, 2).diff(dim=1).flatten().ne(0)
            # Shortcut: read the first two raw ASCII digits, ignore control flow.
            # If both parity bits agree that bit wins; otherwise guess zero.
            parity = torch.tensor(
                [
                    int(all(int(c) % 2 == 1 for c in [d for d in t if d.isdigit()][:2]))
                    for t in texts
                ]
            )
            parity_ok = parity.eq(y.long()).reshape(-1, 2)
            row["panels"][name] = {
                "n": len(y),
                "hits": int(ok.sum()),
                "pairs": len(ok),
                "both": int(ok.all(1).sum()),
                "changed_n": int(changed.sum()),
                "changed_both": int(ok.all(1)[changed].sum()),
                "majority": int((y == float(trainy.mean() >= 0.5)).sum()),
                "oracle": len(y),
                "parity_hits": int(parity_ok.sum()),
                "parity_both": int(parity_ok.all(1).sum()),
                "parity_changed_both": int(parity_ok.all(1)[changed].sum()),
            }
        if seed == 13 and ordered:
            np.savez_compressed(
                output / "weights_seed13.npz",
                **{k: v.detach().numpy() for k, v in model.state_dict().items()},
            )
        results.append(row)
    return results, hashlib.sha256("\n".join(traincodes).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    p.add_argument("--output", type=Path, default=Path("experiments/semantic_code"))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows, hashes = [], {}
    for seed in a.seeds:
        runs, h = run(seed, a.steps, 512, a.output)
        hashes[str(seed)] = h
        rows.extend(runs)
        print(seed, flush=True)
    (a.output / "results.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "train_hashes": hashes,
                "torch": torch.__version__,
                "train_examples_per_seed": 6000,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
