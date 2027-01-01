"""ASC-4: synthesize bounded propagation programs from final answers."""
from dataclasses import dataclass

from agi_ai.asc_active import Probe


def chain(depth, copy, before=b"0", after=b"1"):
    names = [b"k" + bytes([97 + i]) for i in range(depth + 1)]
    writes = [(b"v", after), (names[0], before)]
    writes.extend(zip(names[1:], names[:-1]))
    writes.append((names[0], b"v" if copy else after))
    return Probe(tuple(writes), names[-1])


@dataclass(frozen=True)
class Propagation:
    literal: int
    copy: int

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.literal, self.copy)):
            raise ValueError("expected nonnegative propagation depths")

    def radius(self, value, copy):
        return self.copy if copy else self.literal

    def transition_radius(self, previous, value, copy):
        return self.radius(value, copy)

    def execute(self, probe):
        """Copy current values, replacing previous inbound links on every write."""
        values, children, parent = {}, {}, {}
        for dst, src in probe.writes:
            if dst in parent:
                children[parent.pop(dst)].remove(dst)
            if src.isdigit() and len(src) == 1:
                value = src[0]
                limit = self.transition_radius(values.get(dst), value, False)
            else:
                if src not in values:
                    return None
                node = src
                while node in parent and node != dst:
                    node = parent[node]
                if node == dst:
                    return None
                value = values[src]
                limit = self.transition_radius(values.get(dst), value, True)
                parent[dst] = src
                children.setdefault(src, set()).add(dst)
            values[dst] = value
            frontier = {dst}
            for _ in range(limit):
                frontier = {k for p in frontier for k in children.get(p, ())}
                if not frontier:
                    break
                values.update(dict.fromkeys(frontier, value))
        return values.get(probe.query)


def induce(rules, observe, *, cap=16):
    """Only extend a falsified ASC-2/3 family. Never infer infinity at the cap."""
    if not rules or not 1 <= cap <= 24:
        raise ValueError("need seed rules and a probe cap between 1 and 24")
    live = list(rules)
    trace = []
    depths = []
    for copy in (False, True):
        def ask(depth):
            probe = chain(depth, copy)
            answer = observe(probe)
            trace.append((copy, depth, answer))
            live[:] = [r for r in live if r.execute(probe.render(r)) == answer]
            return answer

        # Establish that the mutation actually takes effect, then bracket
        # the first unaffected descendant by doubling and binary search.
        if ask(0) != 49:
            return None, trace
        low, high = 0, 1
        while True:
            observed = ask(high)
            if observed == 48:
                break
            if observed != 49 or high == cap:
                return None, trace
            low, high = high, min(cap, 2 * high)
        while low + 1 < high:
            mid = (low + high) // 2
            observed = ask(mid)
            if observed == 49:
                low = mid
            elif observed == 48:
                high = mid
            else:
                return None, trace
        depths.append(low)

    if live:
        return None, trace
    model = Propagation(*depths)
    if any(model.execute(chain(d, c)) != y for c, d, y in trace):
        return None, trace
    return model, trace
