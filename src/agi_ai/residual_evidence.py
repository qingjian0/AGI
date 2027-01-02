"""Separate measured residuals from local amplitude hypotheses.

A nonzero residual is not evidence that *all* other changed cells share its
value. Inferred cells never become observations; a repeated inconsistent
measurement invalidates the stationary window. No unobserved value is certified.
"""
from types import MappingProxyType


class ResidualEvidence:
    def __init__(self, height, width):
        if any(type(n) is not int or n < 1 for n in (height, width)):
            raise ValueError("invalid grid")
        self._height, self._width = height, width
        self._observed = {}
        self._conflict = False

    @property
    def observed(self):
        return MappingProxyType(self._observed)

    @property
    def conflict(self):
        return self._conflict

    def _check(self, p):
        if (type(p) is not tuple or len(p) != 2
                or any(type(x) is not int for x in p)
                or not (0 <= p[0] < self._height and 0 <= p[1] < self._width)):
            raise ValueError("invalid point")

    def observe(self, p, value):
        self._check(p)
        if type(value) is not int:
            raise ValueError("invalid residual")
        if p in self._observed and self._observed[p] != value:
            self._conflict = True
        self._observed[p] = value

    def measured(self, p):
        self._check(p)
        return None if self.conflict else self._observed.get(p)

    def propose(self, p, *, min_support=2):
        """A local hypothesis from agreeing measured nonzero neighbors only.

        Do not propagate guessed values. Conflicting amplitudes abstain even
        if one has a majority. A hypothesis is not a certified residual.
        """
        self._check(p)
        if type(min_support) is not int or min_support < 1:
            raise ValueError("invalid support")
        if self.conflict:
            return None
        if p in self._observed:
            return self._observed[p]
        values = [v for (x, y), v in self._observed.items()
                  if v != 0 and max(abs(p[0]-x), abs(p[1]-y)) == 1]
        if len(values) >= min_support and len(set(values)) == 1:
            return values[0]
        return None
