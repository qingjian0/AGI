"""Learn joint binary evidence reliability from externally resolved episodes.

Stable channel IDs and verified historical answers are required. No group labels
or current target answers are used. A fitted pattern law is not a guarantee of
independence or validity after distribution shift.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod

from agi_ai.numeric_cognition import Candidate, Evidence, Mapping


@dataclass(frozen=True, slots=True)
class EvidenceCalibration:
    channels: tuple[str, ...]
    counts: tuple[int, ...]
    alpha: float = 0.5

    def __post_init__(self) -> None:
        if (
            not 1 <= len(self.channels) <= 12
            or len(set(self.channels)) != len(self.channels)
            or any(not c.strip() for c in self.channels)
            or len(self.counts) != 2 ** len(self.channels)
            or any(not isinstance(n, int) or n < 0 for n in self.counts)
            or not sum(self.counts)
            or not isfinite(self.alpha)
            or self.alpha <= 0
        ):
            raise ValueError("invalid calibration")

    @classmethod
    def fit(
        cls, channels: tuple[str, ...], resolved: tuple[tuple[bool, ...], ...],
        *, alpha: float = 0.5,
    ) -> EvidenceCalibration:
        """Fit correctness patterns, one row per independently resolved episode."""
        if not 1 <= len(channels) <= 12:
            raise ValueError("unsupported channel count")
        counts = [0] * (2 ** len(channels))
        for row in resolved:
            if len(row) != len(channels) or any(type(x) is not bool for x in row):
                raise ValueError("expected one Boolean correctness label per channel")
            counts[sum(int(x) << i for i, x in enumerate(row))] += 1
        return cls(channels, tuple(counts), alpha)

    def posterior(self, votes: tuple[bool, ...], *, independent: bool = False) -> float:
        """P(first candidate | votes), with equal prior over the two candidates.

        Each Boolean says whether that channel supports the first candidate.
        Historical accuracy pattern likelihood under the second candidate is
        evaluated at the bitwise complement.
        """
        if len(votes) != len(self.channels) or any(type(x) is not bool for x in votes):
            raise ValueError("expected a complete Boolean vote pattern")
        index = sum(int(x) << i for i, x in enumerate(votes))
        if independent:
            total = sum(self.counts)
            p = [(sum(n for k, n in enumerate(self.counts) if k & (1 << i))
                  + self.alpha) / (total + 2 * self.alpha)
                 for i in range(len(votes))]
            likelihood_a = prod(x if v else 1 - x for x, v in zip(p, votes, strict=True))
            likelihood_b = prod(1 - x if v else x for x, v in zip(p, votes, strict=True))
        else:
            likelihood_a = self.counts[index] + self.alpha
            likelihood_b = self.counts[index ^ (len(self.counts) - 1)] + self.alpha
        return likelihood_a / (likelihood_a + likelihood_b)

    def select(
        self, candidates: tuple[Candidate, ...], evidence: tuple[Evidence, ...],
        *, confidence: float = 0.9, independent: bool = False,
    ) -> Mapping | None:
        """Use stable channel IDs in Evidence.group, not assumed independent groups.

        Exactly one discriminating response per channel is needed. Duplicate or
        missing channels, agreement questions and out-of-candidate answers fail
        closed. Use only with a relevant and independently verified calibration.
        """
        if not 0.5 < confidence < 1:
            raise ValueError("confidence must be in (0.5, 1)")
        if len(candidates) != 2 or candidates[0].mapping == candidates[1].mapping:
            return None
        votes: dict[str, bool] = {}
        for item in evidence:
            if item.group not in self.channels or item.group in votes:
                return None
            obs = item.observation
            answer = (obs.result, obs.carry)
            matches = tuple(c.mapping.predict(obs.query) == answer for c in candidates)
            if matches.count(True) != 1:
                return None
            votes[item.group] = matches[0]
        if set(votes) != set(self.channels):
            return None
        p = self.posterior(tuple(votes[c] for c in self.channels), independent=independent)
        if p >= confidence:
            return candidates[0].mapping
        if 1 - p >= confidence:
            return candidates[1].mapping
        return None
