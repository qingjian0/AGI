"""Offline AST-supervised byte role pointers, controlled paired behavior."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.raw_binding import RawBinding
from experiments.paired_semantics.run import SEEN, UNSEEN, panel


def role_labels(text):
    """Offline annotations only, first byte of each name, numeral or operator."""
    lines = text.splitlines(keepends=True)

    def pos(node):
        return sum(map(len, lines[:node.lineno-1])) + node.col_offset

    tree = ast.parse(text)
    one, two = tree.body[:2]
    if isinstance(tree.body[2], ast.If):
        stmt = tree.body[2]
        test = stmt.test
        on_true, on_false = stmt.body[0].value, stmt.orelse[0].value
    elif isinstance(tree.body[2].value, ast.IfExp):
        stmt = tree.body[2].value
        test, on_true, on_false = stmt.test, stmt.body, stmt.orelse
    else:
        stmt = tree.body[3]
        test = stmt.test
        on_true, on_false = stmt.body[0].value, tree.body[2].value
    left, right = test.left, test.comparators[0]
    operator = pos(left) + len(left.id)
    assert text[operator] in "<>"
    return [pos(one.targets[0]), pos(one.value), pos(two.targets[0]), pos(two.value),
            pos(left), pos(right), operator, pos(on_true), pos(on_false)]


def run(seed, steps, output):
    x, y, texts = panel(seed+300, 3000)
    roles = torch.tensor([role_labels(t) for t in texts])
    held = {}
    for i, (name, names, templates) in enumerate(
        (("same", SEEN, (0, 1)), ("renamed", UNSEEN, (0, 1)),
         ("new_template", SEEN, (2,)), ("joint", UNSEEN, (2,)))
    ):
        hx, hy, ht = panel(seed+13000+i, 512, names, templates, texts)
        held[name] = (hx, hy, ht, torch.tensor([role_labels(t) for t in ht]))
    batches = torch.randint(len(x)//2, (steps, 24),
                            generator=torch.Generator().manual_seed(seed+400))
    rows = []
    for supervised in (False, True):
        torch.manual_seed(seed)
        model = RawBinding()
        opt = torch.optim.Adam(model.parameters(), lr=.002)
        for batch in batches:
            idx = (batch[:, None]*2 + torch.arange(2)).flatten()
            opt.zero_grad(set_to_none=True)
            z, scores = model(x[idx], return_roles=True)
            loss = F.binary_cross_entropy_with_logits(z, y[idx])
            if supervised:
                loss = loss + F.cross_entropy(scores.flatten(0, 1), roles[idx].flatten())
            loss.backward()
            opt.step()
        row = {"seed": seed, "supervised": supervised, "steps": steps,
               "params": sum(p.numel() for p in model.parameters()),
               "train_pairs": len(texts)//2, "role_labels_per_program": 9 if supervised else 0,
               "role_label_exposures": steps*48*9 if supervised else 0, "panels": {}}
        for name, (hx, hy, ht, hr) in held.items():
            with torch.no_grad():
                zz, ss = zip(*(model(chunk, return_roles=True) for chunk in hx.split(128)), strict=True)
                z, s = torch.cat(zz), torch.cat(ss)
            correct = z.ge(0).eq(hy.bool()).reshape(-1, 2)
            rank = z.reshape(-1, 2).argmax(1).eq(hy.reshape(-1, 2).argmax(1))
            row["panels"][name] = {
                "n": len(hy), "correct": int(correct.sum()), "pairs": len(correct),
                "both": int(correct.all(1).sum()), "pair_ranking": int(rank.sum()),
                "role_correct": int(s.argmax(-1).eq(hr).sum()), "role_total": hr.numel(),
                "sha256": hashlib.sha256("\n".join(ht).encode()).hexdigest()}
        if supervised and seed == 13:
            np.savez_compressed(output / "weights_seed13.npz",
                                **{k: v.detach().numpy() for k,v in model.state_dict().items()})
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    p.add_argument("--output", type=Path, default=Path("experiments/raw_binding"))
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    rows = []
    for seed in args.seeds:
        rows.extend(run(seed, args.steps, args.output))
        (args.output / "results.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
