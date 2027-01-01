"""Controlled format diversity and factored event/argument roles."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.compositional_roles import CompositionalRoles
from agi_ai.role_generalization import LexicalBinding
from experiments.paired_semantics.run import execute, program
from experiments.role_generalization.run import TEST, TRAIN, prepare


def variant(names, digits, template, op, cs, ass, bs):
    if template < 3:
        return program(names, digits, template, op, cs, ass, bs)
    text = program(names, digits, 2 if template == 3 else 0, op, cs, ass, bs)
    a, b = names[::-1] if cs else names
    # Held syntax wraps only the condition; no new role labels.
    return text.replace(f"{a}{op}{b}", f"({a}{op}{b})")


def panel(seed, n, names, templates, exclude=()):
    rng = np.random.default_rng(seed)
    used = set(exclude)
    texts, ys = [], []
    while len(texts) < 2 * n:
        names2 = tuple(rng.choice(names, 2, replace=False))
        digits = (2 * int(rng.integers(5)), 2 * int(rng.integers(5)) + 1)
        if rng.integers(2):
            digits = digits[::-1]
        args = (names2, digits, int(rng.choice(templates)), str(rng.choice(("<", ">"))),
                bool(rng.integers(2)), bool(rng.integers(2)))
        pair = [variant(*args, bool(s)) for s in (0, 1)]
        if rng.integers(2):
            pair.reverse()
        if any(p in used for p in pair):
            continue
        labels = [execute(p) for p in pair]
        assert sorted(pair[0]) == sorted(pair[1]) and sorted(labels) == [0, 1]
        texts.extend(pair)
        ys.extend(labels)
        used.update(pair)
    ids, exact, _, roles = prepare(texts)
    return ids, exact, roles, torch.tensor(ys, dtype=torch.float32), texts


def main():
    torch.set_num_threads(1)
    out = Path(__file__).parent
    rows = []
    for seed in (13, 29, 47):
        # Matched pair counts, updates, batch draws and supervised roles.
        data = {name: panel(seed + 2000, 1200, TRAIN, kinds)
                for name, kinds in (("single", (0,)), ("mixed", (0, 1, 2)))}
        exclude = data["single"][-1] + data["mixed"][-1]
        held = {name: panel(seed + 5000 + i, 128, names, kinds, exclude)
                for i, (name, names, kinds) in enumerate((
                    ("old_if", TRAIN, (0,)), ("new_name_ternary", TEST, (2,)),
                    ("held_wrapped_ternary", TEST, (3,)), ("held_wrapped_if", TEST, (4,))))}
        batches = torch.randint(1200, (180, 16), generator=torch.Generator().manual_seed(seed))
        for fmt, cls in (("single", CompositionalRoles), ("mixed", CompositionalRoles),
                         ("mixed", LexicalBinding)):
            ids, eq, roles, y, _ = data[fmt]
            torch.manual_seed(seed)
            model = cls()
            opt = torch.optim.Adam(model.parameters(), lr=.003)
            for batch in batches:
                idx = (2 * batch[:, None] + torch.arange(2)).flatten()
                z, s = model(ids[idx], eq[idx], return_roles=True)
                loss = F.binary_cross_entropy_with_logits(z, y[idx])
                loss = loss + F.cross_entropy(s.flatten(0, 1), roles[idx].flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            row = {"seed": seed, "format": fmt, "model": cls.__name__, "updates": 180,
                   "parameters": sum(p.numel() for p in model.parameters()), "panels": {}}
            for name, (hi, he, hr, hy, ht) in held.items():
                with torch.no_grad():
                    z, s = model(hi, he, return_roles=True)
                correct = z.ge(0).eq(hy.bool()).reshape(-1, 2)
                row["panels"][name] = {"correct": int(correct.sum()), "n": len(hy),
                    "both": int(correct.all(1).sum()), "pairs": len(correct),
                    "role_correct": int(s.argmax(-1).eq(hr).sum()), "role_total": hr.numel(),
                    "sha256": hashlib.sha256("\n".join(ht).encode()).hexdigest()}
            if seed == 13 and fmt == "mixed" and cls is CompositionalRoles:
                np.savez_compressed(out / "weights_seed13.npz",
                                    **{k: v.detach().numpy() for k, v in model.state_dict().items()})
            rows.append(row)
            (out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    main()
