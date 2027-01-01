"""Learn token pointers to branch operands using training-only AST supervision."""

import ast
import io
import json
import keyword
import random
import tokenize
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).parent
VOCAB = ["PAD", "IDENT", "NUM", *keyword.kwlist, "(", ")", ":", "<", "=", ","]
TOKEN_IDS = {s: i for i, s in enumerate(VOCAB)}


def example(rng, held):
    x, threshold = rng.randrange(10), rng.randrange(10)
    a, b = rng.sample(range(10), 2)
    while a % 2 == b % 2:
        a, b = rng.sample(range(10), 2)
    name = rng.choice(("argument", "item") if held else ("x", "value", "n"))
    prefix = f"def f({name}):\n"
    if rng.random() < 0.5:
        prefix += f" unused = {rng.randrange(10)}\n"
    if held == "branch":
        body = f" if {name} < {threshold}:\n  result = {a}\n else:\n  result = {b}\n return result\n"
    elif held:
        body = f" result = {a} if {name} < {threshold} else {b}\n return result\n"
    elif rng.random() < 0.5:
        body = f" if {name} < {threshold}:\n  return {a}\n return {b}\n"
    else:
        body = f" return {a} if {name} < {threshold} else {b}\n"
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
    roles = [call, cond.comparators[0], left, right]
    tokens = [
        t
        for t in tokenize.generate_tokens(io.StringIO(source).readline)
        if t.type in (tokenize.NAME, tokenize.NUMBER, tokenize.OP)
    ]
    positions = {t.start: i for i, t in enumerate(tokens)}
    targets = [positions[(n.lineno, n.col_offset)] for n in roles]
    ids, digits = [], []
    for t in tokens:
        if t.type == tokenize.NUMBER:
            ids.append(TOKEN_IDS["NUM"])
            digits.append(int(t.string))
        else:
            ids.append(TOKEN_IDS.get(t.string, TOKEN_IDS["IDENT"]))
            digits.append(-1)
    # Execute only our restricted generated template.
    ns = {}
    exec(compile(tree, "<generated>", "exec"), ns)  # noqa: S102
    label = ns["f"](x) % 2
    return ids, digits, targets, label


def dataset(seed, count, held):
    rng = random.Random(seed)
    rows = [example(rng, held) for _ in range(count)]
    length = max(len(r[0]) for r in rows)
    ids = torch.tensor([r[0] + [0] * (length - len(r[0])) for r in rows])
    digits = torch.tensor([r[1] + [-1] * (length - len(r[1])) for r in rows])
    return (
        ids,
        digits,
        torch.tensor([r[2] for r in rows]),
        torch.tensor([r[3] for r in rows]),
    )


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), 32, padding_idx=0)
        self.encoder = nn.GRU(32, 48, batch_first=True, bidirectional=True)
        self.pointer = nn.Linear(96, 4)
        self.classifier = nn.Sequential(
            nn.Linear(40, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    def forward(self, ids, digits, oracle=None):
        lengths = (ids != 0).sum(1).cpu()
        packed = pack_padded_sequence(
            self.embedding(ids), lengths, batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.encoder(packed)
        encoded, _ = pad_packed_sequence(
            encoded, batch_first=True, total_length=ids.size(1)
        )
        logits = self.pointer(encoded).transpose(1, 2)
        logits = logits.masked_fill((digits < 0).unsqueeze(1), -1e4)
        values = F.one_hot(digits.clamp_min(0), 10).float()
        if oracle is None:
            slots = logits.softmax(-1) @ values
        else:
            slots = values.gather(1, oracle.unsqueeze(-1).expand(-1, -1, 10))
        return logits, self.classifier(slots.flatten(1))


@torch.no_grad()
def evaluate(model, data):
    ids, digits, roles, labels = data
    pointers = correct = oracle = 0
    for ix in torch.arange(len(ids)).split(64):
        p, z = model(ids[ix], digits[ix])
        _, o = model(ids[ix], digits[ix], roles[ix])
        pointers += int((p.argmax(-1) == roles[ix]).all(1).sum())
        correct += int((z.argmax(1) == labels[ix]).sum())
        oracle += int((o.argmax(1) == labels[ix]).sum())
    return {
        "n": len(ids),
        "all_pointers": pointers,
        "correct": correct,
        "oracle_correct": oracle,
    }


def main():
    torch.set_num_threads(1)
    train = dataset(111, 4096, False)
    held = dataset(222, 1024, True)
    rows = []
    for seed in (51, 71, 89):
        torch.manual_seed(seed)
        model = Reader()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(600):
            idx = torch.randint(len(train[0]), (64,))
            ids, digits, roles, labels = (v[idx] for v in train)
            p, z = model(ids, digits)
            loss = F.cross_entropy(p.flatten(0, 1), roles.flatten()) + F.cross_entropy(
                z, labels
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        rows.append(dict(seed=seed, **evaluate(model, held)))
    (ROOT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
