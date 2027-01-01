"""ASC-3: bounded experiment synthesis for ASC-2 version spaces."""
from dataclasses import dataclass
from itertools import product
from random import Random


@dataclass(frozen=True)
class Probe:
    writes: tuple
    query: bytes

    def render(self, rule):
        chunks = []
        for key, value in self.writes:
            pair = (value, key) if rule.reverse else (key, value)
            chunks.append(rule.assign.join(pair) + rule.end)
        return b"".join(chunks) + rule.ask + self.query


def programs(max_writes=3, names=(b"a", b"b")):
    """Generate only initialized reads. Edges point from later to earlier names."""
    def extend(prefix, bound):
        if prefix:
            for name in names:
                if name in bound:
                    yield Probe(prefix, name)
        if len(prefix) == max_writes:
            return
        for dst, src in product(names, (*names, b"0", b"1")):
            if src in names and (src not in bound or src >= dst):
                continue
            yield from extend(prefix + ((dst, src),), bound | {dst})

    if max_writes < 1:
        raise ValueError("positive write budget required")
    yield from extend((), set())


def compile_probes(rules, max_writes=3):
    """Identical candidate table for both policies. Syntax must already be known."""
    if len({(r.assign, r.end, r.ask, r.reverse) for r in rules}) != 1:
        raise ValueError("need a nonempty, syntax-aligned rule set")
    table = []
    for probe in programs(max_writes):
        data = probe.render(rules[0])
        predictions = tuple(r.execute(data) for r in rules)
        if None not in predictions:
            table.append((probe, data, predictions))
    return tuple(table)


def explore(rules, table, observe, *, budget, policy="active", seed=0):
    """Minimize worst remaining group, or sample uniformly without replacement."""
    if policy not in ("active", "random") or budget < 0:
        raise ValueError("invalid policy or budget")
    pool = list(table)
    live = list(range(len(rules)))
    rng = Random(seed)
    trace = []
    while pool and len(live) > 1 and len(trace) < budget:
        if policy == "active":
            def cost(i):
                answers = [pool[i][2][j] for j in live]
                return max(answers.count(a) for a in answers), len(pool[i][0].writes), i
            chosen = min(range(len(pool)), key=cost)
            if cost(chosen)[0] == len(live):
                break
        else:
            chosen = rng.randrange(len(pool))
        probe, data, predictions = pool.pop(chosen)
        answer = observe(probe)
        if answer is None:
            break
        live = [j for j in live if predictions[j] == answer]
        trace.append((data.decode("ascii"), answer, len(live)))
    return [rules[j] for j in live], trace


def transfer_challenge(rules):
    """Find a short probe that distinguishes live from snapshot at two hops."""
    live = next(r for r in rules if r.aliases and not r.first)
    snapshot = next(r for r in rules if not r.aliases and not r.first)
    for probe in programs(4, (b"a", b"b", b"c")):
        if sum(v.isalpha() for _, v in probe.writes) < 2:
            continue
        # Both links must already exist before the final mutation.
        if probe.writes[-1][1].isalpha() or not all(
            v.isalpha() for _, v in probe.writes[1:3]
        ):
            continue
        parents = {k: v for k, v in probe.writes}
        if parents.get(parents.get(probe.query), b"").isalpha():
            data = probe.render(live)
            if live.execute(data) != snapshot.execute(data):
                return probe
    raise ValueError("no two-hop discriminator")


def challenge(rules, probe, observe):
    if not rules:
        return []
    data = probe.render(rules[0])
    answer = observe(probe)
    return [r for r in rules if answer is not None and r.execute(data) == answer]
