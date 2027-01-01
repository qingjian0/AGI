"""ASC-7. Finite program synthesis for bounded digit-transition radii."""
from collections import Counter
from dataclasses import dataclass
from random import Random
from itertools import combinations_with_replacement, product

from agi_ai.asc_growth import Propagation, chain

DOMAIN = tuple((a, b, c) for a, b, c in product(range(10), range(10), range(2)) if a != b)
OPS = {"gap": lambda x, y: abs(x-y), "add": lambda x, y: min(15, x+y),
       "min": min, "max": max}


def interpret(expr, a, b, c):
    if isinstance(expr, str):
        return {"old": a, "new": b, "copy": int(c)}[expr]
    if type(expr) is int and 1 <= expr <= 3:
        return expr
    op, left, right = expr
    return OPS[op](interpret(left, a, b, c), interpret(right, a, b, c))


@dataclass(frozen=True)
class Program(Propagation):
    expr: object

    def transition_radius(self, previous, value, copy):
        if previous is None:
            return 0
        return interpret(self.expr, previous-48, value-48, copy)


def grammar():
    """Keep a smallest representative per distinct behavior on DOMAIN."""
    programs = {tuple(interpret(e, *x) for x in DOMAIN): e
                for e in ("old", "new", "copy", 1, 2, 3)}
    leaves = list(programs)
    for pairs in (combinations_with_replacement(leaves, 2), None):
        if pairs is None:
            pairs = product(leaves, list(programs)[len(leaves):])
        for left, right in pairs:
            for op, fn in OPS.items():
                key = tuple(map(fn, left, right))
                programs.setdefault(key, (op, programs[left], programs[right]))
    return programs


def measure(answer, a, b, copy):
    """Four endpoint observations assuming a monotone cutoff in [0,15]."""
    low, high = 0, 16
    while high-low > 1:
        mid = (low+high)//2
        result = answer(chain(mid, bool(copy), bytes([48+a]), bytes([48+b])))
        if result == 48+b:
            low = mid
        elif result == 48+a:
            high = mid
        else:
            raise ValueError("unexpected endpoint")
    return low


def learn(programs, train, answer, *, rng=None, budget=16):
    candidates, remaining, rows = list(programs), list(train), []
    for step in range(budget):
        if len(candidates) <= 1 or not remaining:
            break
        choices = [i for i in remaining if step >= 2 or DOMAIN[i][2] == step]
        if not choices:
            choices = remaining

        def score(i):
            counts = Counter(p[i] for p in candidates)
            return sum(n*n for n in counts.values())

        i = rng.choice(choices) if rng else min(choices, key=score)
        remaining.remove(i)
        a, b, c = DOMAIN[i]
        radius = measure(answer, a, b, c)
        rows.append((bool(c), b+48, a+48, radius))
        candidates = [p for p in candidates if p[i] == radius]
    # Challenge a unique survivor on three unused training transitions.
    if len(candidates) == 1:
        if len(remaining) < 3:
            return None, rows, 1
        for i in Random(42).sample(remaining, 3):
            a, b, c = DOMAIN[i]
            radius = measure(answer, a, b, c)
            rows.append((bool(c), b+48, a+48, radius))
            if candidates[0][i] != radius:
                return None, rows, 0
    expr = programs[candidates[0]] if len(candidates) == 1 else None
    return expr, rows, len(candidates)
