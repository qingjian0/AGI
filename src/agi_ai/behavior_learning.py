"""Real CPython behavior examples, with paired changed outcomes.

Only a fixed allowlist of local functions is executed offline. Raw prompts
include natural docstrings, demonstration calls/results and one query. Held
families are different source modules, not a random split of near copies.
"""
from __future__ import annotations

import builtins
import hashlib
import heapq
import inspect
import operator
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TRAIN = {
    "operator.getitem": operator.getitem,
    "operator.indexOf": operator.indexOf,
    "operator.sub": operator.sub,
    "operator.mod": operator.mod,
    "heapq.nsmallest": heapq.nsmallest,
    "heapq.nlargest": heapq.nlargest,
}
HELD = {
    "builtins.divmod": builtins.divmod,
    "statistics.mode": statistics.mode,
    "statistics.multimode": statistics.multimode,
}
FUNCTIONS = TRAIN | HELD


@dataclass(frozen=True)
class BehaviorCase:
    family: str
    call: bytes
    answer: bytes


def _case(family, args):
    fn = FUNCTIONS[family]
    call = (family + "(" + ", ".join(repr(v) for v in args) + ")").encode("ascii")
    return BehaviorCase(family, call, (repr(fn(*args)) + "\n").encode("ascii"))


def _arguments(family, rng):
    a, b, c, d = rng.sample(range(1, 10), 4)
    if family == "operator.getitem":
        index = rng.randrange(4)
        items = [a, b, c, d]
        other = items.copy()
        j = (index + rng.randrange(1, 4)) % 4
        other[index], other[j] = other[j], other[index]
        return (items, index), (other, index)
    if family == "operator.indexOf":
        items = [a, b, c, d]
        j, k = rng.sample(range(4), 2)
        other = items.copy()
        other[j], other[k] = other[k], other[j]
        return (items, items[j]), (other, items[j])
    if family in ("operator.sub", "operator.mod", "builtins.divmod"):
        # More than one digit per argument supplies enough independent test cases.
        x, y = 10 * a + b, 10 * c + d
        return (x, y), (y, x)
    if family in ("heapq.nsmallest", "heapq.nlargest"):
        x, y = rng.sample([1, 2, 3], 2)
        return (x, [y, a, b, c, d]), (y, [x, a, b, c, d])
    if family in ("statistics.mode", "statistics.multimode"):
        # Equal counts, different first occurrence order. These real functions
        # document and implement encounter-order tie behavior.
        return ([a, b, c, a, b, d],), ([b, a, c, a, b, d],)
    raise ValueError("unknown family")


def pairs(family, rng, count, *, forbidden=()):
    """Return count disjoint query pairs; all pairs have equal byte multisets."""
    if family not in FUNCTIONS or count < 1:
        raise ValueError("unknown family or nonpositive count")
    used = set(forbidden)
    out = []
    for _ in range(count * 500):
        left, right = (_case(family, x) for x in _arguments(family, rng))
        if (left.call == right.call or left.answer == right.answer
                or left.call in used or right.call in used):
            continue
        assert Counter(left.call) == Counter(right.call)
        used.update((left.call, right.call))
        if rng.randrange(2):
            left, right = right, left
        out.append((left, right))
        if len(out) == count:
            return out
    raise RuntimeError("pair sample exhausted")


def prompt(case, support, *, ordered=True):
    """No answer/candidate information about query is present in its prompt."""
    doc = inspect.getdoc(FUNCTIONS[case.family]) or ""
    header = doc.splitlines()[0].encode("utf-8") + b"\n"
    demonstrations = b"".join(s.call + b" -> " + s.answer for s in support)
    # Order ablation applies only to query bytes; all demonstration evidence
    # and docstrings remain identical, thus both paired inputs become identical.
    query = case.call if ordered else bytes(sorted(case.call))
    return header + demonstrations + query + b" -> "


def example_pair(family, pair, rng, *, forbidden=(), support_count=2):
    """Both members receive identical support, sampled away from test queries."""
    bad = set(forbidden) | {x.call for x in pair}
    supp = [a for a, _ in pairs(family, rng, support_count, forbidden=bad)]
    return [(case, supp) for case in pair]


def evaluation_panel(families, seed, count):
    rng = random.Random(seed)
    rows = {f: pairs(f, rng, count) for f in families}
    exclusion = {case.call for panel in rows.values() for pair in panel for case in pair}
    return {f: [example_pair(f, pair, rng, forbidden=exclusion) for pair in panel]
            for f, panel in rows.items()}, exclusion


def training_batch(rng, size, forbidden):
    if size < 2 or size % 2:
        raise ValueError("even batch size required")
    examples = []
    for _ in range(size // 2):
        family = rng.choice(tuple(TRAIN))
        pair, = pairs(family, rng, 1, forbidden=forbidden)
        examples.extend(example_pair(family, pair, rng, forbidden=forbidden))
    return examples


def encode(examples, *, ordered=True):
    """Training target includes all output bytes and terminal newline only."""
    import torch
    ps = [prompt(case, supp, ordered=ordered) for case, supp in examples]
    answers = [case.answer for case, _ in examples]
    lengths = [len(p)+len(a)-1 for p, a in zip(ps, answers, strict=True)]
    shape = (len(ps), max(lengths))
    x, y = torch.zeros(shape, dtype=torch.long), torch.zeros(shape, dtype=torch.long)
    observed = torch.zeros(shape, dtype=torch.bool)
    target = torch.zeros_like(observed)
    for i, (p, a, n) in enumerate(zip(ps, answers, lengths, strict=True)):
        raw = p+a
        x[i, :n], y[i, :n] = torch.tensor(list(raw[:-1])), torch.tensor(list(raw[1:]))
        observed[i, :n] = True
        target[i, len(p)-1:n] = True
    return x, y, observed, target


def panel_digest(panel):
    sha = hashlib.sha256()
    for family in panel:
        for pair in panel[family]:
            for case, support in pair:
                sha.update(prompt(case, support) + b"\x00" + case.answer + b"\x00")
    return sha.hexdigest()


def source_manifest():
    """Runtime version and hashes; built-in implementation has no Python file."""
    result = {}
    for family, function in FUNCTIONS.items():
        module = sys.modules[family.split(".")[0]]
        path = getattr(module, "__file__", None)
        raw = Path(path).read_bytes() if path and Path(path).is_file() else None
        result[family] = {
            "module": module.__name__,
            "python_source_sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
            "docstring_sha256": hashlib.sha256((inspect.getdoc(function) or "").encode()).hexdigest(),
        }
    return {"python": sys.version, "functions": result}
