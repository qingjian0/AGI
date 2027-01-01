"""Test comparison direction under syntax and distractor shifts."""

import ast
import io
import json
import random
import tokenize
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.structure_memory.run import MemoryReader
from experiments.structure_reader.run import TOKEN_IDS, VOCAB

GT = len(VOCAB)
ROOT = Path(__file__).parent


def make_data(seed, count, held, noisy=None, augmented=False):
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        x, threshold = rng.sample(range(10), 2)
        a, b = rng.sample(range(10), 2)
        while a % 2 == b % 2:
            a, b = rng.sample(range(10), 2)
        name = rng.choice(("argument", "item") if held else ("x", "value", "n"))
        noise = [
            rng.randrange(10)
            for _ in range(
                rng.randint(1, 3) if (held if noisy is None else noisy) else rng.randrange(2)
            )
        ]
        for op in ("<", ">"):
            prefix = f"def f({name}):\n"
            prefix += "".join(f" unused{i} = {v}\n" for i, v in enumerate(noise))
            if held:
                body = f" if {name} {op} {threshold}:\n  result = {a}\n else:\n  result = {b}\n return result\n"
            elif augmented:
                if rng.random() < 0.5:
                    body = f" if {name} {op} {threshold}:\n  return {a}\n else:\n  return {b}\n"
                else:
                    body = f" result = {a} if {name} {op} {threshold} else {b}\n return result\n"
            elif rng.random() < 0.5:
                body = f" if {name} {op} {threshold}:\n  return {a}\n return {b}\n"
            else:
                body = f" return {a} if {name} {op} {threshold} else {b}\n"
            source = prefix + body + f"f({x})\n"
            tree = ast.parse(source)
            cond = next(n for n in ast.walk(tree) if isinstance(n, ast.Compare))
            expr = next((n for n in ast.walk(tree) if isinstance(n, ast.IfExp)), None)
            if expr is not None:
                left, right = expr.body, expr.orelse
            else:
                branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If))
                left = branch.body[0].value
                right = branch.orelse[0].value if branch.orelse else tree.body[0].body[-1].value
            call = tree.body[-1].value.args[0]
            tokens = [
                t
                for t in tokenize.generate_tokens(io.StringIO(source).readline)
                if t.type in (tokenize.NAME, tokenize.NUMBER, tokenize.OP)
            ]
            pos = {t.start: i for i, t in enumerate(tokens)}
            roles = [
                pos[(n.lineno, n.col_offset)] for n in (call, cond.comparators[0], left, right)
            ]
            ids, digits = [], []
            for t in tokens:
                if t.type == tokenize.NUMBER:
                    ids.append(TOKEN_IDS["NUM"])
                    digits.append(int(t.string))
                else:
                    ids.append(
                        GT if t.string == ">" else TOKEN_IDS.get(t.string, TOKEN_IDS["IDENT"])
                    )
                    digits.append(-1)
            ns = {}
            exec(compile(tree, "<generated>", "exec"), ns)  # noqa: S102
            rows.append((ids, digits, roles, ns["f"](x) % 2))
    length = max(len(r[0]) for r in rows)
    return (
        torch.tensor([r[0] + [0] * (length - len(r[0])) for r in rows]),
        torch.tensor([r[1] + [-1] * (length - len(r[1])) for r in rows]),
        torch.tensor([r[2] for r in rows]),
        torch.tensor([r[3] for r in rows]),
    )


class ComparisonModel(MemoryReader):
    def __init__(self, direction):
        super().__init__()
        self.direction = direction
        self.reader.embedding = nn.Embedding(len(VOCAB) + 1, 32, padding_idx=0)
        self.head = nn.Sequential(nn.Linear(24 * 24 + 2, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, ids, digits, oracle=None):
        pointers, slots = self.reader(ids, digits, oracle)
        state = self.write_slots(slots.reshape(-1, 4, 10))
        op = torch.stack(((ids == TOKEN_IDS["<"]).any(1), (ids == GT).any(1)), 1).float()
        if not self.direction:
            op = torch.zeros_like(op)
        return pointers, self.head(torch.cat((state.flatten(1), op), 1))


@torch.no_grad()
def evaluate(model, data):
    ids, digits, roles, labels = data
    correct = exact = both = 0
    for ix in torch.arange(len(ids)).split(64):
        p, z = model(ids[ix], digits[ix])
        hit = z.argmax(1) == labels[ix]
        correct += int(hit.sum())
        both += int(hit.reshape(-1, 2).all(1).sum())
        exact += int((p.argmax(-1) == roles[ix]).all(1).sum())
    return {"n": len(ids), "correct": correct, "both": both, "all_pointers": exact}


def main():
    torch.set_num_threads(1)
    train = make_data(111, 4096, False)
    held = make_data(222, 512, True)
    rows = []
    for seed in (51, 71, 89):
        for direction in (False, True):
            torch.manual_seed(seed)
            model = ComparisonModel(direction)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            for _ in range(600):
                pairs = torch.randint(len(train[0]) // 2, (32,)) * 2
                ix = torch.stack((pairs, pairs + 1), 1).flatten()
                ids, digits, roles, labels = (v[ix] for v in train)
                p, z = model(ids, digits)
                loss = F.cross_entropy(p.flatten(0, 1), roles.flatten()) + F.cross_entropy(
                    z, labels
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            rows.append({"seed": seed, "direction": direction, **evaluate(model, held)})
    (ROOT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
