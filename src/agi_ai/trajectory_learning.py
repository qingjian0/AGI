"""Paired, actually executed integer pipelines with optional state supervision.

Only trusted, fixed CPython API callables are invoked to generate labels.
The model receives raw bytes, not an execution engine or operation features.
The compact pipeline grammar is intentionally synthetic; this experiment
cannot establish general program or natural-language understanding.
"""
import hashlib
import itertools
import math
import operator
import random
from dataclasses import dataclass

TRAIN_APIS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "xor": operator.xor,
}
HELD_APIS = {"gcd": math.gcd, "lcm": math.lcm}
APIS = TRAIN_APIS | HELD_APIS
HELD_COMBINATIONS = {frozenset(("add", "mul")), frozenset(("sub", "xor"))}
SEEN_COMBINATIONS = tuple(
    p for p in itertools.combinations(TRAIN_APIS, 2)
    if frozenset(p) not in HELD_COMBINATIONS and p != ("add", "sub")
)


@dataclass(frozen=True)
class Pipeline:
    start: int
    operations: tuple[tuple[str, int], ...]

    def prompt(self, trace=False):
        body = "|".join(f"{name}({arg})" for name, arg in self.operations)
        suffix = "states:" if trace else "result:"
        return f"{self.start}|{body}|{suffix}".encode("ascii")

    def execute(self):
        if type(self.start) is not int or not -9 <= self.start <= 9:
            raise ValueError("invalid start")
        if not 1 <= len(self.operations) <= 3:
            raise ValueError("invalid pipeline length")
        x = self.start
        values = []
        for name, arg in self.operations:
            if name not in APIS or type(arg) is not int or not 1 <= arg <= 5:
                raise ValueError("invalid operation or argument")
            x = APIS[name](x, arg)
            values.append(x)
        return tuple(values)

    def answer(self, trace=False):
        states = self.execute()
        serial = ",".join(map(str, states)) if trace else str(states[-1])
        return (serial + "\n").encode("ascii")


def sample_pair(rng: random.Random, split):
    """Swap the first two actual calls, retaining exactly the prompt bytes."""
    if split in ("train", "seen", "depth3"):
        options = SEEN_COMBINATIONS
    elif split == "composition":
        options = tuple(sorted(tuple(sorted(p)) for p in HELD_COMBINATIONS))
    elif split == "api":
        options = tuple(itertools.product(TRAIN_APIS, HELD_APIS))
    else:
        raise ValueError("unknown split")
    for _ in range(200):
        names = rng.choice(options)
        start = rng.randrange(-5, 10)
        a, b = ((name, rng.randrange(1, 6)) for name in names)
        rest = ((rng.choice(tuple(TRAIN_APIS)), rng.randrange(1, 6)),) if split == "depth3" else ()
        p = Pipeline(start, (a, b) + rest)
        q = Pipeline(start, (b, a) + rest)
        if p.answer() != q.answer() and max(map(abs, p.execute()+q.execute())) <= 99:
            if rng.randrange(2):
                p, q = q, p
            return p, q
    raise RuntimeError("unable to generate distinct bounded outcomes")


def make_panel(split, seed, count, forbidden=()):
    rng = random.Random(seed)
    forbidden = set(forbidden)
    result = []
    for _ in range(count*1000):
        pair = sample_pair(rng, split)
        keys = {p.prompt() for p in pair}
        if keys & forbidden:
            continue
        result.append(pair)
        forbidden.update(keys)
        if len(result)==count:
            return tuple(result), forbidden
    raise RuntimeError("not enough distinct prompts")


def panel_digest(pairs):
    data = b"".join(p.prompt()+p.answer()+p.answer(True) for pair in pairs for p in pair)
    return hashlib.sha256(data).hexdigest()


def encode(rows, trace=False):
    """Teacher forcing with target mask strictly after observed program."""
    import torch
    text = [p.prompt(trace) + p.answer(trace) for p in rows]
    width = max(map(len, text))-1
    x = torch.zeros((len(rows), width), dtype=torch.long)
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.bool)
    observed = torch.zeros_like(x, dtype=torch.bool)
    for i, (p, raw) in enumerate(zip(rows, text, strict=True)):
        x[i, :len(raw)-1] = torch.tensor(list(raw[:-1]))
        y[i, :len(raw)-1] = torch.tensor(list(raw[1:]))
        observed[i, :len(raw)-1] = True
        mask[i, len(p.prompt(trace))-1:len(raw)-1] = True
    return x, y, observed, mask
