"""Finite partial-map evidence under an explicitly stationary current window.

Historical observations are hypotheses about the current law, not certificates.
Only fresh observations certify the queried trajectory; fresh contradictions
invalidate this window. No guarantee is possible for silent changes after it.
"""
from types import MappingProxyType


class LawEvidence:
    __slots__ = ("_conflict", "_current", "_history", "_shift_witness", "_size")

    def __init__(self, size, history=None):
        if type(size) is not int or size < 2:
            raise ValueError("invalid state space")
        self._size = size
        self._history = {} if history is None else dict(history)
        self._current = {}
        self._conflict = False
        self._shift_witness = False
        for x, y in self._history.items():
            self._check(x)
            self._check(y)

    @property
    def size(self):
        return self._size

    @property
    def history(self):
        return MappingProxyType(self._history)

    @property
    def current(self):
        return MappingProxyType(self._current)

    @property
    def conflict(self):
        return self._conflict

    @property
    def shift_witness(self):
        return self._shift_witness

    def _check(self, x):
        if type(x) is not int or not 0 <= x < self.size:
            raise ValueError("invalid state")

    def observe(self, x, y):
        self._check(x)
        self._check(y)
        if x in self._current and self._current[x] != y:
            self._conflict = True
        if x in self._history and self._history[x] != y:
            self._shift_witness = True
        self._current[x] = y

    def trace(self, start, depth):
        """Return (endpoint, missing key); endpoint certified only if complete.

        Jump full cycles only after all cycle edges were actually observed in
        this stationary window. At most O(size) edges visited.
        """
        self._check(start)
        if type(depth) is not int or depth < 0:
            raise ValueError("invalid depth")
        if self.conflict:
            return None, None
        visited = {}
        remaining = depth
        while remaining:
            if start not in self._current:
                return None, start
            if start in visited:
                loop = visited[start] - remaining
                remaining %= loop
                if not remaining:
                    break
                # Less than one cycle remains; avoid considering stale counters.
                visited.clear()
            visited[start] = remaining
            start = self._current[start]
            remaining -= 1
        return start, None

    def next_query(self, targets):
        """Prioritize live unresolved trajectory edges, then old anchor checks."""
        if self.conflict:
            return None
        for start, depth in targets:
            _, missing = self.trace(start, depth)
            if missing is not None:
                return missing
        return next((x for x in self._history if x not in self._current), None)

    def affine_candidates(self, *, historical=False):
        """Diagnostic finite affine family; never a certificate of unknown law."""
        evidence = dict(self._history) if historical else {}
        evidence.update(self._current)
        return tuple((a, b) for a in range(self.size) for b in range(self.size)
                     if all((a*x+b) % self.size == y for x, y in evidence.items()))
