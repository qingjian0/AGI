"""Typed evidence provenance records and predictive pairwise dependence estimates.

The estimator measures historical association between channel correctness labels.
It does not identify causal ancestry or prove source independence.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt


@dataclass(frozen=True, slots=True)
class ResolvedEvidenceEpisode:
    """One episode whose target was resolved independently of its channels."""

    episode_id: str
    channel_ids: tuple[str, ...]
    correctness: tuple[bool, ...]
    query_family: str
    target_verified: bool
    verification_id: str
    source_versions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.episode_id.strip() or not self.query_family.strip():
            raise ValueError("episode_id and query_family must not be empty")
        if not self.verification_id.strip():
            raise ValueError("an independent verification_id is required")
        if not self.target_verified:
            raise ValueError("only independently verified episodes can be calibrated")
        if len(self.channel_ids) != len(self.correctness):
            raise ValueError("each available channel needs one correctness label")
        if len(set(self.channel_ids)) != len(self.channel_ids):
            raise ValueError("channel_ids must be unique within an episode")
        if any(not channel.strip() for channel in self.channel_ids):
            raise ValueError("channel IDs must not be empty")
        if any(type(value) is not bool for value in self.correctness):
            raise ValueError("correctness labels must be Boolean")
        version_channels = tuple(channel for channel, _ in self.source_versions)
        if len(set(version_channels)) != len(version_channels):
            raise ValueError("source version entries must have unique channel IDs")
        if not set(version_channels).issubset(self.channel_ids):
            raise ValueError("source versions may only refer to available channels")
        if any(not channel.strip() or not version.strip()
               for channel, version in self.source_versions):
            raise ValueError("source version IDs and values must not be empty")


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    """Shrunk correctness correlation for one pair of evidence channels."""

    left: str
    right: str
    correlation: float
    weight: float
    observations: int

    def __post_init__(self) -> None:
        if not self.left or not self.right or self.left == self.right:
            raise ValueError("a dependency edge needs two distinct channels")
        if not isfinite(self.correlation) or not -1.0 <= self.correlation <= 1.0:
            raise ValueError("correlation must be finite and in [-1, 1]")
        if not isfinite(self.weight) or not 0.0 <= self.weight <= 1.0:
            raise ValueError("weight must be finite and in [0, 1]")
        if self.observations < 0:
            raise ValueError("observations must be nonnegative")


@dataclass(frozen=True, slots=True)
class PairwiseDependencyModel:
    """Pairwise predictive dependence estimates from resolved historical episodes.

    Edges are symmetric associations of correctness outcomes, not causal links.
    Sparse pairs are shrunk toward zero; unobserved pairs receive zero weight.
    """

    channels: tuple[str, ...]
    edges: tuple[DependencyEdge, ...]
    prior_strength: float
    min_pair_observations: int

    def __post_init__(self) -> None:
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError("channels must be nonempty and unique")
        if any(not channel.strip() for channel in self.channels):
            raise ValueError("channel IDs must not be empty")
        if not isfinite(self.prior_strength) or self.prior_strength <= 0:
            raise ValueError("prior_strength must be positive and finite")
        if self.min_pair_observations < 2:
            raise ValueError("min_pair_observations must be at least two")
        expected = {
            (self.channels[i], self.channels[j])
            for i in range(len(self.channels))
            for j in range(i + 1, len(self.channels))
        }
        actual = {(edge.left, edge.right) for edge in self.edges}
        if actual != expected:
            raise ValueError("exactly one ordered edge is required for every channel pair")

    @classmethod
    def fit(
        cls,
        channels: tuple[str, ...],
        episodes: tuple[ResolvedEvidenceEpisode, ...],
        *,
        prior_strength: float = 10.0,
        min_pair_observations: int = 2,
    ) -> PairwiseDependencyModel:
        """Fit pairwise correctness correlations using verified episodes only."""
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("channels must be nonempty and unique")
        if any(not channel.strip() for channel in channels):
            raise ValueError("channel IDs must not be empty")
        if not isfinite(prior_strength) or prior_strength <= 0:
            raise ValueError("prior_strength must be positive and finite")
        if min_pair_observations < 2:
            raise ValueError("min_pair_observations must be at least two")
        if not episodes:
            raise ValueError("at least one independently verified episode is required")
        allowed = set(channels)
        for episode in episodes:
            if not episode.target_verified:
                raise ValueError("unverified episode in calibration data")
            if not set(episode.channel_ids).issubset(allowed):
                raise ValueError("episode contains a channel outside the fitted schema")

        edges: list[DependencyEdge] = []
        for i, left in enumerate(channels):
            for right in channels[i + 1:]:
                paired: list[tuple[bool, bool]] = []
                for episode in episodes:
                    labels = dict(zip(episode.channel_ids, episode.correctness, strict=True))
                    if left in labels and right in labels:
                        paired.append((labels[left], labels[right]))
                count = len(paired)
                correlation = 0.0
                if count >= min_pair_observations:
                    x = [float(a) for a, _ in paired]
                    y = [float(b) for _, b in paired]
                    mean_x = sum(x) / count
                    mean_y = sum(y) / count
                    covariance = sum((a - mean_x) * (b - mean_y)
                                     for a, b in zip(x, y, strict=True)) / count
                    variance_x = sum((a - mean_x) ** 2 for a in x) / count
                    variance_y = sum((b - mean_y) ** 2 for b in y) / count
                    denominator = sqrt(variance_x * variance_y)
                    if denominator > 0:
                        raw = covariance / denominator
                        correlation = raw * count / (count + prior_strength)
                edges.append(DependencyEdge(
                    left, right, correlation, abs(correlation), count
                ))
        return cls(channels, tuple(edges), prior_strength, min_pair_observations)

    def dependence(self, left: str, right: str) -> float:
        """Return absolute shrunk correlation, or zero for an unknown/self pair."""
        if left == right or left not in self.channels or right not in self.channels:
            return 0.0
        a, b = sorted((left, right), key=self.channels.index)
        for edge in self.edges:
            if edge.left == a and edge.right == b:
                return edge.weight
        return 0.0

    def correlation(self, left: str, right: str) -> float:
        """Return signed shrunk correlation, or zero for an unknown/self pair."""
        if left == right or left not in self.channels or right not in self.channels:
            return 0.0
        a, b = sorted((left, right), key=self.channels.index)
        for edge in self.edges:
            if edge.left == a and edge.right == b:
                return edge.correlation
        return 0.0
