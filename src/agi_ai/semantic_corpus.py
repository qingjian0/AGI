"""Actual CPython documentation and observed behavior, with held-source pairs.

The task is to select the description of an opaque operation from its input
and observed output. Documentation comes from local CPython, not model-written
descriptions. Input sampling and task framing are synthetic. The oracle calls
only the fixed operations defined here, never executes prompt text.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import operator
import posixpath
import random
import string
from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    source: str
    operations: tuple
    sample: object


def _word(rng):
    return "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 7)))


def _mixed(rng):
    return (_word(rng).upper() + _word(rng),)


def _spaces(rng):
    return (" " * rng.randrange(1, 4) + _word(rng) + " " * rng.randrange(1, 4),)


def _integers(rng):
    return rng.randint(2, 40), rng.randint(2, 40)


def _float(rng):
    return (rng.randrange(-100, 100) + rng.choice((.25, .5, .75)),)


def _path(rng):
    return ("/" + _word(rng) + "/" + _word(rng) + "/" + _word(rng),)


TRAIN_FAMILIES = {
    "case": Family("builtins.str", (str.lower, str.upper), _mixed),
    "strip": Family("builtins.str", (str.lstrip, str.rstrip), _spaces),
    "capital": Family("builtins.str", (str.swapcase, str.capitalize), _mixed),
    "sum_difference": Family("_operator", (operator.add, operator.sub), _integers),
    "product_quotient": Family("_operator", (operator.mul, operator.floordiv), _integers),
    "order": Family("_operator", (operator.lt, operator.gt), _integers),
    "bit": Family("_operator", (operator.and_, operator.or_), _integers),
}
HELD_FAMILIES = {
    "rounding": Family("math", (math.floor, math.ceil), _float),
    "divisor_multiple": Family("math", (math.gcd, math.lcm), _integers),
    "path_component": Family("posixpath", (posixpath.basename, posixpath.dirname), _path),
}
ALL = TRAIN_FAMILIES | HELD_FAMILIES


def description(fn):
    """Verbatim primary paragraph of the installed interpreter's docstring."""
    return inspect.getdoc(fn).split("\n\n")[0].encode("utf-8")


def source_manifest():
    import platform

    return {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "families": {
            name: {"split": "train" if name in TRAIN_FAMILIES else "held",
                   "source": f.source,
                   "doc_sha256": [hashlib.sha256(description(fn)).hexdigest()
                                  for fn in f.operations],
                   "operations": [fn.__name__ for fn in f.operations]}
            for name, f in ALL.items()
        },
    }


@dataclass(frozen=True)
class Example:
    family: str
    prompt: bytes
    answer: bytes
    observation: bytes


def group(name, rng):
    """Two genuine different outcomes, each with both descriptions' orders.

    All four labels are balanced by construction. Swapping the order preserves
    the prompt byte multiset, so a bag-of-bytes system cannot solve both.
    """
    f = ALL[name]
    for _ in range(100):
        args = f.sample(rng)
        results = [repr(fn(*args)).encode("utf-8") for fn in f.operations]
        if results[0] != results[1]:
            break
    else:
        raise RuntimeError("failed to generate distinguishable observations")
    docs = tuple(description(fn) for fn in f.operations)
    input_bytes = repr(args).encode("utf-8")
    rows = []
    for observed, result in enumerate(results):
        obs = b"Input: " + input_bytes + b"\nResult: " + result
        for order in ((0, 1), (1, 0)):
            prompt = (b"Which description matches?\n0: " + docs[order[0]]
                      + b"\n1: " + docs[order[1]] + b"\n" + obs + b"\nAnswer: ")
            rows.append(Example(name, prompt, str(order.index(observed)).encode(), obs))
    return tuple(rows)


def make_groups(split, seed, count, *, forbidden=()):
    """Deterministic groups per family; enforce prompt isolation."""
    if split not in ("train", "held") or count < 1:
        raise ValueError("invalid split or group count")
    families = TRAIN_FAMILIES if split == "train" else HELD_FAMILIES
    rng = random.Random(seed)
    seen = set(forbidden)
    result = []
    for family in families:
        accepted = 0
        for _ in range(count * 500):
            rows = group(family, rng)
            if any(row.prompt in seen for row in rows):
                continue
            result.append(rows)
            seen.update(row.prompt for row in rows)
            accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise ValueError("too few distinct examples")
    return result


def batch(rows):
    """One next-byte supervision point per complete prompt, no supplied answer."""
    import torch

    width = max(len(row.prompt) for row in rows)
    x = torch.zeros((len(rows), width), dtype=torch.long)
    valid = torch.zeros_like(x, dtype=torch.bool)
    labels = torch.tensor([row.answer[0] for row in rows], dtype=torch.long)
    for i, row in enumerate(rows):
        x[i, :len(row.prompt)] = torch.tensor(list(row.prompt))
        valid[i, :len(row.prompt)] = True
    return x, valid, labels


def logits_at_answer(model, rows):
    import torch

    x, valid, labels = batch(rows)
    logits = model(x, mask=valid)
    return logits[torch.arange(len(rows)), valid.sum(1)-1], labels


def lexical_guess(row):
    """A simple answer-blind, order-sensitive lexical matching baseline."""
    import re

    before, rest = row.prompt.split(b"\n0: ", 1)[1].split(b"\n1: ", 1)
    after = rest.split(b"\nInput: ", 1)[0]
    words = set(re.findall(rb"[a-zA-Z]+", row.observation.lower()))
    a = len(words.intersection(re.findall(rb"[a-zA-Z]+", before.lower())))
    b = len(words.intersection(re.findall(rb"[a-zA-Z]+", after.lower())))
    return b"1" if b > a else b"0"
