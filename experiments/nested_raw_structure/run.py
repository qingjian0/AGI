"""Same-byte-multiset conditional trees; no role labels during training."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.nested_raw_structure import RawNestedBinding, lexical_events

TRAIN = ("aa", "ab", "ac", "ba", "bb", "bc", "ca", "cb")
TEST = ("abcx", "abcy", "abcz", "abcd", "abce", "abcf")


def expression(level, node, flip, depth, a, b, leaves, conditions):
    if level == depth:
        return (a, b)[leaves[node - (2 ** depth - 1)] ^ flip]
    op, swap = conditions[node]
    left, right = (b, a) if swap else (a, b)
    yes = expression(level + 1, node * 2 + 1, flip, depth, a, b, leaves, conditions)
    no = expression(level + 1, node * 2 + 2, flip, depth, a, b, leaves, conditions)
    return f"({yes} if {left}{op}{right} else {no})"


def panel(seed, n, depths, names, operators=("<", ">"), exclude=()):
    rng = np.random.default_rng(seed)
    seen = set(exclude)
    texts, labels = [], []
    while len(texts) < 2 * n:
        a, b = rng.choice(names, 2, replace=False)
        x, y = 2 * int(rng.integers(5)), 2 * int(rng.integers(5)) + 1
        if rng.integers(2):
            x, y = y, x
        assignments = [f"{a}={x}", f"{b}={y}"]
        if rng.integers(2):
            assignments.reverse()
        depth = int(rng.choice(depths))
        leaves = rng.permutation([0, 1] * (2 ** (depth - 1))).tolist()
        conditions = [(str(rng.choice(operators)), bool(rng.integers(2)))
                      for _ in range(2 ** depth - 1)]
        pair = ["\n".join(assignments) + f"\nout={expression(0, 0, flip, depth, a, b, leaves, conditions)}%2\n"
                for flip in (0, 1)]
        if rng.integers(2):
            pair.reverse()
        if any(t in seen for t in pair):
            continue
        yy = []
        for text in pair:
            scope = {}
            # Only internally generated, closed arithmetic expressions execute.
            exec(compile(text, "<fixture>", "exec"), {"__builtins__": {}}, scope)  # noqa: S102
            yy.append(scope["out"])
        assert sorted(yy) == [0, 1] and sorted(pair[0]) == sorted(pair[1])
        seen.update(pair)
        texts.extend(pair)
        labels.extend(yy)
    return torch.stack([lexical_events(t) for t in texts]), torch.tensor(labels, dtype=torch.float32), texts


def main():
    torch.set_num_threads(1)
    rows = []
    out = Path(__file__).parent
    for seed in (13, 29, 47):
        train, y, texts = panel(seed + 1000, 800, (1, 2), TRAIN)
        held = {name: panel(seed + 2000 + i, 128, depths, TEST, ops, texts)
                for i, (name, depths, ops) in enumerate((
                    ("rename_depth1", (1,), ("<", ">")),
                    ("rename_depth2", (2,), ("<", ">")),
                    ("unseen_depth3", (3,), ("<", ">")),
                    ("unseen_operator_depth2", (2,), ("<=", ">=")),
                ))}
        batches = torch.randint(len(y) // 2, (180, 16), generator=torch.Generator().manual_seed(seed))
        for relational in (False, True):
            torch.manual_seed(seed)
            model = RawNestedBinding(relational=relational)
            opt = torch.optim.Adam(model.parameters(), lr=.003)
            for batch in batches:
                idx = (2 * batch[:, None] + torch.arange(2)).flatten()
                z = model(train[idx])
                loss = F.binary_cross_entropy_with_logits(z, y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            row = {"seed": seed, "relational": relational, "updates": 180,
                   "params": sum(p.numel() for p in model.parameters()), "panels": {}}
            for name, (x, hy, ht) in held.items():
                with torch.no_grad():
                    z = torch.cat([model(chunk) for chunk in x.split(32)])
                ok = z.ge(0).eq(hy.bool()).reshape(-1, 2)
                ranked = z.reshape(-1, 2).argmax(1).eq(hy.reshape(-1, 2).argmax(1))
                row["panels"][name] = {"correct": int(ok.sum()), "n": len(hy),
                    "both": int(ok.all(1).sum()), "pairs": len(ok),
                    "rank": int(ranked.sum()),
                    "sha256": hashlib.sha256("\n".join(ht).encode()).hexdigest()}
            rows.append(row)
            (out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(row, flush=True)
            if seed == 13 and relational:
                np.savez_compressed(out / "weights_seed13.npz",
                                    **{k:v.detach().numpy() for k,v in model.state_dict().items()})


if __name__ == "__main__":
    main()
