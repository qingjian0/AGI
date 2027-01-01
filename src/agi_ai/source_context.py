"""Context-conditioned predictive evidence law, not causal provenance."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from agi_ai.evidence_calibration import EvidenceCalibration


@dataclass(frozen=True)
class ContextCalibration:
    channels: tuple[str, ...]
    models: dict
    minimum: int = 32

    @staticmethod
    def context(family, versions, channels):
        v = dict(versions)
        if len(v) != len(versions) or set(v) != set(channels):
            return None
        return family, tuple(v[x] for x in channels)

    @classmethod
    def fit(cls, channels, episodes, minimum=32):
        if not 1 <= len(channels) <= 12 or len(set(channels)) != len(channels):
            raise ValueError("invalid channel schema")
        if minimum < 1:
            raise ValueError("invalid minimum")
        seen_ids, verification_ids = set(), set()
        groups = defaultdict(list)
        for ep in episodes:
            if ep.episode_id in seen_ids or ep.verification_id in verification_ids:
                raise ValueError("repeated episode or verification")
            seen_ids.add(ep.episode_id)
            verification_ids.add(ep.verification_id)
            context = cls.context(ep.query_family, ep.source_versions, channels)
            if context is None or set(ep.channel_ids) != set(channels):
                continue
            c = dict(zip(ep.channel_ids, ep.correctness, strict=True))
            groups[context].append(tuple(c[x] for x in channels))
        models = {
            k: EvidenceCalibration.fit(channels, tuple(rows))
            for k, rows in groups.items()
            if len(rows) >= minimum
        }
        return cls(channels, models, minimum)

    def posterior(self, votes, family, versions, independent=False):
        context = self.context(family, versions, self.channels)
        model = self.models.get(context)
        return None if model is None else model.posterior(votes, independent=independent)

    def select(self, candidates, evidence, family, versions, confidence=0.9, independent=False):
        context = self.context(family, versions, self.channels)
        model = self.models.get(context)
        return (
            None
            if model is None
            else model.select(candidates, evidence, confidence=confidence, independent=independent)
        )
