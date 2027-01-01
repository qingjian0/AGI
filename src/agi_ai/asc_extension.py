"""ASC-8: staged search and reuse of bounded modular programs."""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from random import Random

from agi_ai.asc_growth import Propagation
from agi_ai.asc_synthesis import DOMAIN, OPS, grammar, interpret, measure


def run(expr, a, b, c):
    if type(expr) in (str, int):
        return interpret(expr, a, b, c)
    if expr[0] == "modpoly":
        _, m, xy, x, y, z, bias = expr
        return (xy*a*b + x*a + y*b + z*c + bias) % m
    op, left, right = expr
    return OPS[op](run(left, a, b, c), run(right, a, b, c))


@dataclass(frozen=True)
class Extended(Propagation):
    expr: object

    def transition_radius(self, previous, value, copy):
        if previous is None:
            return 0
        return run(self.expr, previous-48, value-48, int(copy))


def polynomials():
    for m in range(2, 17):
        for coeff in product(range(3), repeat=5):
            yield ("modpoly", m, *coeff)


def compositions(macros):
    for macro in macros:
        yield macro
        yield from ((op, macro, arg) for op in OPS
                    for arg in ("old", "new", "copy", 1, 2, 3))


def stages(library, exhaustive, reserve=()):
    yield "base", grammar().values()
    if library:
        yield "reuse", compositions(library)
    if reserve:
        yield "reserve", compositions(reserve)
    yield "expand", polynomials()
    if exhaustive:
        yield "compose", compositions(polynomials())


def learn(train, answer, library=(), *, seed=42, budget=24, exhaustive=False, reserve=()):
    """Budget counts measured transitions including eight fresh checks."""
    observed = {}
    trace = []
    rng = Random(seed)
    remaining = sorted(set(train))

    def observe(i):
        remaining.remove(i)
        observed[i] = measure(answer, *DOMAIN[i])
        return observed[i]

    for name, expressions in stages(library, exhaustive, reserve):
        pool = {}
        scanned = 0
        for expr in expressions:
            scanned += 1
            if all(run(expr, *DOMAIN[i]) == v for i, v in observed.items()):
                pool.setdefault(tuple(run(expr, *x) for x in DOMAIN), expr)
        trace.append((name, scanned, len(pool)))
        while len(pool) > 1:
            if not remaining or len(observed) >= budget-8:
                return None, trace, observed

            def score(i):
                return sum(n*n for n in Counter(p[i] for p in pool).values())

            i = min(remaining, key=score)
            if score(i) == len(pool)**2:
                return None, trace, observed
            value = observe(i)
            pool = {p: expr for p, expr in pool.items() if p[i] == value}
        if pool:
            if len(remaining) < 8 or len(observed)+8 > budget:
                return None, trace, observed
            key, expr = next(iter(pool.items()))
            if all(observe(i) == key[i] for i in rng.sample(remaining, 8)):
                return expr, trace, observed
    return None, trace, observed
