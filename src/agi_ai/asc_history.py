"""ASC-6: refine the dependency set when identical writes have different effects."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from agi_ai.asc_growth import Propagation, chain


@dataclass(frozen=True)
class History(Propagation):
    fields: tuple
    exceptions: tuple

    def transition_radius(self, previous, value, copy):
        inputs = (copy, value, previous)
        key = tuple(inputs[i] for i in self.fields)
        for pattern, radius in self.exceptions:
            if tuple(pattern) == key:
                return radius
        return self.radius(value, copy)


def collect(observe, cap=16):
    """Probe every distinct digit transition. Equal-value writes are unidentifiable here."""
    if not 1 <= cap <= 24:
        raise ValueError("invalid probe depth")
    rows = []
    for copy in (False, True):
        for value in range(48, 58):
            for old in range(48, 58):
                if old == value:
                    continue
                def ask(depth):
                    return observe(chain(depth, copy, bytes([old]), bytes([value])))

                if ask(0) != value or ask(cap) != old:
                    return None
                lo, hi = 0, cap
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    result = ask(mid)
                    if result == value:
                        lo = mid
                    elif result == old:
                        hi = mid
                    else:
                        return None
                rows.append((copy, value, old, lo))
    return rows


def fit(rows, *, allow_history=True):
    """Minimize conflicts, then number of features. Ties prefer earlier features."""
    if not rows:
        raise ValueError("no observations")
    defaults = [Counter(r[3] for r in rows if r[0] == c).most_common(1)[0][0]
                for c in (False, True)]
    available = range(3 if allow_history else 2)
    best = None
    for size in range(1, len(available) + 1):
        for fields in combinations(available, size):
            if 0 not in fields:
                continue
            groups = {}
            for r in rows:
                key = tuple(r[i] for i in fields)
                groups.setdefault(key, Counter())[r[3]] += 1
            errors, overrides = 0, []
            for key, counts in groups.items():
                radius, count = counts.most_common(1)[0]
                errors += counts.total() - count
                if radius != defaults[int(key[0])]:
                    overrides.append((key, radius))
            if best is None or errors < best[0]:
                best = errors, History(*defaults, fields, tuple(overrides))
    return best


def recall(models, observe, budget=2):
    """Probe an unlabeled environment for the best split among known models."""
    live = list(models)
    asked = []
    for _ in range(budget):
        if len(live) < 2:
            break
        best = len(live)
        for copy in (False, True):
            for new in range(48, 58):
                for old in range(48, 58):
                    if old == new:
                        continue
                    radii = {m.transition_radius(old, new, copy) for m in live}
                    for depth in sorted(radii - {0}):
                        p = chain(depth, copy, bytes([old]), bytes([new]))
                        answers = [m.execute(p) for m in live]
                        worst = max(Counter(answers).values())
                        if worst < best:
                            best = worst
                            chosen = p, answers, (copy, old, new, depth)
        if best == len(live):
            break
        probe, predicted, spec = chosen
        answer = observe(probe)
        asked.append((*spec, answer))
        live = [m for m, y in zip(live, predicted) if y == answer]
    return (live[0] if len(live) == 1 else None), asked
