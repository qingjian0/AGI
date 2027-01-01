"""Learn numeric symbol coordinates from observations, then verify competing mappings.

A small inspectable cognition module. The integer arithmetic family, radix and
operation labels are supplied; symbol-to-value coordinates are not. This is not
a language model or evidence of autonomous operator discovery.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True, slots=True)
class Query:
    """One known operation on two raw bytes and an incoming carry/borrow."""

    op: str
    left: int
    right: int
    carry: int

    def __post_init__(self) -> None:
        if self.op not in ("+", "-") or self.carry not in (0, 1):
            raise ValueError("unknown operator or carry")
        if not 0 <= self.left <= 255 or not 0 <= self.right <= 255:
            raise ValueError("symbols must be bytes")


@dataclass(frozen=True, slots=True)
class Observation:
    query: Query
    result: int
    carry: int

    def __post_init__(self) -> None:
        if not 0 <= self.result <= 255 or self.carry not in (0, 1):
            raise ValueError("invalid observation")


@dataclass(frozen=True, slots=True)
class Mapping:
    """A learned bijection in the supplied numeric operation family."""

    symbols: bytes
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.symbols) < 2 or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("a unique symbol alphabet is required")
        if sorted(self.values) != list(range(len(self.symbols))):
            raise ValueError("coordinates must be a complete bijection")

    def predict(self, query: Query) -> tuple[int, int]:
        a = self.values[self.symbols.index(query.left)]
        b = self.values[self.symbols.index(query.right)]
        base = len(self.symbols)
        total = a + b + query.carry if query.op == "+" else a - b - query.carry
        carry = int(total >= base) if query.op == "+" else int(total < 0)
        return self.symbols[self.values.index(total % base)], carry

    def execute(self, op: str, left: bytes, right: bytes) -> tuple[bytes, int]:
        """Fixed-width operation on two big-endian raw symbol strings.

        Length is not restricted; overflow or underflow is returned separately.
        This typed boundary is not a raw natural-language or Python parser.
        """
        if op not in ("+", "-") or not left or len(left) != len(right):
            raise ValueError("operation requires equal, nonempty digit strings")
        carry = 0
        out = bytearray()
        for a, b in zip(reversed(left), reversed(right), strict=True):
            result, carry = self.predict(Query(op, a, b, carry))
            out.append(result)
        out.reverse()
        return bytes(out), carry


@dataclass(frozen=True, slots=True)
class Candidate:
    mapping: Mapping
    support: int
    observations: int


@dataclass(frozen=True, slots=True)
class Evidence:
    """One answer plus an externally known independence group identifier."""

    group: str
    observation: Observation

    def __post_init__(self) -> None:
        if not self.group.strip():
            raise ValueError("group must not be empty")


@dataclass(frozen=True, slots=True)
class Selection:
    mapping: Mapping | None
    group_votes: tuple[int, ...]
    independent_groups: int


def _equation(symbols: bytes, observation: Observation) -> list[float]:
    n = len(symbols)
    q = observation.query
    sign = 1 if q.op == "+" else -1
    row = [0.0] * (n + 1)
    row[symbols.index(q.left)] += 1
    row[symbols.index(q.right)] += sign
    row[symbols.index(observation.result)] -= 1
    row[-1] = float(sign * (n * observation.carry - q.carry))
    return row


def _solve(rows: list[list[float]], n: int) -> tuple[int, ...] | None:
    """Eliminate a small overdetermined system; reject inconsistent/ambiguous fits."""
    a = [r.copy() for r in rows]
    rank = 0
    for col in range(n):
        pivot = max(range(rank, len(a)), key=lambda i: abs(a[i][col]), default=-1)
        if pivot < 0 or abs(a[pivot][col]) < 1e-9:
            return None
        a[rank], a[pivot] = a[pivot], a[rank]
        v = a[rank][col]
        a[rank] = [x / v for x in a[rank]]
        for i, row in enumerate(a):
            if i == rank:
                continue
            v = row[col]
            if abs(v) > 1e-9:
                a[i] = [x - v * y for x, y in zip(row, a[rank], strict=True)]
        rank += 1
    values = tuple(round(a[i][-1]) for i in range(n))
    if sorted(values) != list(range(n)):
        return None
    # Exact integer-valued constraints certify the returned candidate, not just fit.
    if any(abs(sum(v * x for v, x in zip(values, r[:-1], strict=True)) - r[-1]) > 1e-8
           for r in rows):
        return None
    return values


def learn_candidates(
    symbols: bytes,
    observations: tuple[Observation, ...],
    *,
    attempts: int = 192,
    seed: int = 0,
    min_support_fraction: float = 0.4,
    residual_search: bool = False,
) -> tuple[Candidate, ...]:
    """Learn several mappings from mixed records, without candidate coordinates.

    Random minimal-subset search plus exact constraint verification. Duplicate
    records do not inflate the support denominator. Search is bounded and may
    miss an actual regime; candidates are not necessarily true target mappings.
    """
    n = len(symbols)
    if n < 2 or len(set(symbols)) != n or attempts < 1:
        raise ValueError("invalid alphabet or search budget")
    if not 0.0 < min_support_fraction <= 1.0:
        raise ValueError("invalid support threshold")
    unique = tuple(dict.fromkeys(observations))
    if len(unique) < n:
        return ()
    rows = [_equation(symbols, obs) for obs in unique]
    rng = Random(seed)
    size = min(n + 2, len(rows))
    found: dict[tuple[int, ...], Candidate] = {}
    residual: list[int] = []
    for step in range(attempts):
        # Alternate uniform and residual-conditioned proposals. A disagreement
        # must be an observed constraint, never an oracle target label.
        if residual_search and residual and step % 2:
            anchor = rng.choice(residual)
            ids = rng.sample([i for i in range(len(rows)) if i != anchor], size - 1)
            values = _solve([rows[anchor], *(rows[i] for i in ids)], n)
        else:
            values = _solve(rng.sample(rows, size), n)
        if values is None or values in found:
            continue
        model = Mapping(symbols, values)
        support = sum(model.predict(o.query) == (o.result, o.carry) for o in unique)
        if support / len(unique) >= min_support_fraction:
            found[values] = Candidate(model, support, len(unique))
            if residual_search:
                leader = max(found.values(), key=lambda c: c.support).mapping
                residual = [i for i, o in enumerate(unique)
                            if leader.predict(o.query) != (o.result, o.carry)]
    return tuple(sorted(found.values(), key=lambda c: (-c.support, c.mapping.values)))


def disagreement_query(
    candidates: tuple[Candidate, ...],
    queries: tuple[Query, ...],
) -> Query | None:
    """Maximize number of disagreeing candidate pairs; no target labels."""
    def score(query: Query) -> int:
        groups = Counter(c.mapping.predict(query) for c in candidates)
        return len(candidates) ** 2 - sum(n * n for n in groups.values())

    if not queries or len(candidates) < 2:
        return None
    best = max(queries, key=score)
    return best if score(best) > 0 else None


def agreement_probe(
    candidates: tuple[Candidate, ...],
    queries: tuple[Query, ...],
    preceding: tuple[Query, ...] = (),
) -> Query | None:
    """Challenge shared predictions using poorly covered input symbols."""
    if len(candidates) < 2:
        return None
    matches = tuple(q for q in queries if len({c.mapping.predict(q) for c in candidates}) == 1)
    if not matches:
        return None
    counts = Counter(x for q in preceding for x in (q.left, q.right))
    return min(matches, key=lambda q: (counts[q.left] + counts[q.right], q.left == q.right))


def select_mapping(
    candidates: tuple[Candidate, ...],
    evidence: tuple[Evidence, ...],
    *,
    min_groups: int = 3,
    min_margin: int = 1,
    reject_unmatched: bool = False,
) -> Selection:
    """Select only from independently grouped evidence, with abstention.

    Each group can cast one vote for a uniquely best matching candidate. Group
    provenance is supplied, not inferred. Neither many votes nor consensus
    proves truth if group independence is wrongly declared.
    """
    if min_groups < 1 or min_margin < 1:
        raise ValueError("invalid selection threshold")
    if len(candidates) < 2 or len({c.mapping for c in candidates}) != len(candidates):
        return Selection(None, tuple(0 for _ in candidates), 0)
    if reject_unmatched and any(
        not any(c.mapping.predict(e.observation.query) ==
                (e.observation.result, e.observation.carry) for c in candidates)
        for e in evidence
    ):
        return Selection(None, tuple(0 for _ in candidates), 0)
    groups: dict[str, set[Observation]] = defaultdict(set)
    for e in evidence:
        groups[e.group].add(e.observation)
    votes = [0] * len(candidates)
    for observations in groups.values():
        scores = [
            sum(c.mapping.predict(o.query) == (o.result, o.carry) for o in observations)
            for c in candidates
        ]
        highest = max(scores)
        # Never count a group that agrees with no candidate or ties.
        if highest > 0 and scores.count(highest) == 1:
            votes[scores.index(highest)] += 1
    total = sum(votes)
    order = sorted(range(len(votes)), key=lambda i: (-votes[i], i))
    best, second = order[:2]
    chosen = (
        candidates[best].mapping
        if total >= min_groups and votes[best] - votes[second] >= min_margin
        else None
    )
    return Selection(chosen, tuple(votes), total)
