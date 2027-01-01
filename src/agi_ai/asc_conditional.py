"""ASC-5: finite conditional transition induction and bounded action search."""
from collections import Counter
from dataclasses import dataclass
from itertools import product

from agi_ai.asc_active import Probe
from agi_ai.asc_growth import Propagation, chain


@dataclass(frozen=True)
class Conditional(Propagation):
    """Default radii plus sparse overrides keyed by ASCII digit and write type."""
    overrides: tuple

    def radius(self, value, copy):
        for digit, kind, depth in self.overrides:
            if (digit, kind) == (value, copy):
                return depth
        return super().radius(value, copy)


def learn(observe, cap=16):
    """Identify monotone cutoffs on initialized chains. Reject unbounded cells."""
    if not 1 <= cap <= 24:
        raise ValueError("cap must be in [1, 24]")
    trace, cells, defaults = [], {}, []
    for copy in (False, True):
        for digit in range(48, 58):
            before = 48 + (digit - 47) % 10

            def ask(depth):
                answer = observe(chain(depth, copy, bytes([before]), bytes([digit])))
                trace.append((copy, digit, depth, answer))
                return answer

            if ask(0) != digit or ask(cap) != before:
                return None, trace
            lo, hi = 0, cap
            while hi - lo > 1:
                mid = (hi + lo) // 2
                answer = ask(mid)
                if answer == digit:
                    lo = mid
                elif answer == before:
                    hi = mid
                else:
                    return None, trace
            cells[digit, copy] = lo
        counts = Counter(cells[d, copy] for d in range(48, 58))
        defaults.append(counts.most_common(1)[0][0])
    overrides = tuple((d, c, n) for (d, c), n in cells.items() if n != defaults[int(c)])
    return Conditional(*defaults, overrides), trace


def plan(model, prefix, actions, goals, *, horizon=2, budget=64):
    """Shortest predicted plan in an explicit action alphabet, no simulator access."""
    if model is None:
        return None
    if horizon < 0 or budget < 1 or not goals:
        raise ValueError("invalid search limits or empty goal")
    for depth in range(horizon + 1):
        for steps in product(actions, repeat=depth):
            if budget == 0:
                return None
            budget -= 1
            if all(model.execute(Probe(prefix + steps, k)) == v for k, v in goals.items()):
                return steps
    return None
