"""Typed evidence provenance records and predictive pairwise dependence estimates.

The estimator measures historical association between channel correctness labels.
It does not identify causal ancestry or prove source independence.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, isfinite, sqrt

from agi_ai.numeric_cognition import Candidate, Evidence, Selection, select_mapping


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



@dataclass(frozen=True, slots=True)
class AnchorOutcome:
    """Agreement with a delayed, independently grounded anchor observation."""

    episode_id: str
    issued_tick: int
    verified_tick: int
    agreement: bool
    anchor_id: str
    independently_grounded: bool

    def __post_init__(self) -> None:
        if not self.episode_id.strip() or not self.anchor_id.strip():
            raise ValueError("episode_id and anchor_id must not be empty")
        if self.issued_tick < 0 or self.verified_tick < self.issued_tick:
            raise ValueError("verification cannot precede the issued tick")
        if type(self.agreement) is not bool or type(self.independently_grounded) is not bool:
            raise ValueError("agreement and grounding flags must be Boolean")
        if not self.independently_grounded:
            raise ValueError("anchor outcome must be independently grounded")


@dataclass(frozen=True, slots=True)
class DriftDecision:
    """One fixed-block exact-binomial drift decision."""

    tick: int
    sample_size: int
    agreements: int
    p_value: float
    detected: bool
    baseline_agreement: float
    direction: str


class DelayedAnchorDriftMonitor:
    """One-shot fixed-block drift detector using only verified anchor outcomes.

    The monitor does not inspect an outcome before its verified_tick. It uses
    an exact binomial tail under a frozen baseline agreement probability.
    Anchor independence and baseline stationarity are external assumptions.
    """

    def __init__(
        self,
        baseline_agreement: float,
        *,
        sample_size: int = 21,
        false_alarm_alpha: float = 0.01,
        direction: str = "lower",
    ) -> None:
        if not isfinite(baseline_agreement) or not 0.0 < baseline_agreement < 1.0:
            raise ValueError("baseline_agreement must be finite and in (0, 1)")
        if sample_size < 1:
            raise ValueError("sample_size must be positive")
        if not isfinite(false_alarm_alpha) or not 0.0 < false_alarm_alpha < 1.0:
            raise ValueError("false_alarm_alpha must be finite and in (0, 1)")
        if direction not in ("lower", "upper"):
            raise ValueError("direction must be 'lower' or 'upper'")
        self.baseline_agreement = baseline_agreement
        self.sample_size = sample_size
        self.false_alarm_alpha = false_alarm_alpha
        self.direction = direction
        self._pending: list[AnchorOutcome] = []
        self._seen: set[str] = set()
        self._verified: list[AnchorOutcome] = []
        self._last_tick = -1
        self._decision: DriftDecision | None = None

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def verified_count(self) -> int:
        return len(self._verified)

    def submit(self, outcome: AnchorOutcome) -> None:
        """Queue an outcome; its label is unavailable until advance reaches its tick."""
        if outcome.episode_id in self._seen:
            raise ValueError("duplicate anchor episode")
        self._seen.add(outcome.episode_id)
        self._pending.append(outcome)

    def advance(self, tick: int) -> DriftDecision | None:
        """Reveal due anchor labels and decide once the first full block is ready."""
        if tick < self._last_tick:
            raise ValueError("monitor ticks must be monotonic")
        self._last_tick = tick
        if self._decision is not None:
            return self._decision
        due = sorted(
            (item for item in self._pending if item.verified_tick <= tick),
            key=lambda item: (item.verified_tick, item.issued_tick, item.episode_id),
        )
        due_ids = {item.episode_id for item in due}
        self._pending = [item for item in self._pending if item.episode_id not in due_ids]
        self._verified.extend(due)
        if len(self._verified) < self.sample_size:
            return None
        block = self._verified[:self.sample_size]
        agreements = sum(item.agreement for item in block)
        n = self.sample_size
        p = self.baseline_agreement
        if self.direction == "lower":
            p_value = sum(
                comb(n, k) * p**k * (1.0 - p) ** (n - k)
                for k in range(agreements + 1)
            )
        else:
            p_value = sum(
                comb(n, k) * p**k * (1.0 - p) ** (n - k)
                for k in range(agreements, n + 1)
            )
        self._decision = DriftDecision(
            tick=tick,
            sample_size=n,
            agreements=agreements,
            p_value=min(1.0, p_value),
            detected=p_value <= self.false_alarm_alpha,
            baseline_agreement=p,
            direction=self.direction,
        )
        return self._decision



def select_mapping_with_dependency_guard(
    candidates: tuple[Candidate, ...],
    evidence: tuple[Evidence, ...],
    dependency_model: PairwiseDependencyModel,
    *,
    dependence_threshold: float = 0.25,
    min_groups: int = 3,
    min_margin: int = 1,
    reject_unmatched: bool = False,
) -> Selection:
    """Apply the E317 selector after conservatively collapsing dependent channels.

    Evidence.group must contain a stable channel ID from dependency_model.
    Channels with a shrunk dependence at or above the threshold are merged.
    Pairs with too few co-observations are also merged: missing evidence is not
    treated as proof of independence. This is a conservative connected-
    component approximation, not causal source discovery.
    """
    if not isfinite(dependence_threshold) or not 0.0 <= dependence_threshold <= 1.0:
        raise ValueError("dependence_threshold must be finite and in [0, 1]")
    zero_votes = tuple(0 for _ in candidates)
    if not candidates:
        return Selection(None, zero_votes, 0)
    if any(item.group not in dependency_model.channels for item in evidence):
        return Selection(None, zero_votes, 0)

    parent = {channel: channel for channel in dependency_model.channels}

    def find(channel: str) -> str:
        while parent[channel] != channel:
            parent[channel] = parent[parent[channel]]
            channel = parent[channel]
        return channel

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            # Stable representative keeps grouping deterministic.
            if dependency_model.channels.index(root_left) <= dependency_model.channels.index(root_right):
                parent[root_right] = root_left
            else:
                parent[root_left] = root_right

    for edge in dependency_model.edges:
        insufficient = edge.observations < dependency_model.min_pair_observations
        if insufficient or edge.weight >= dependence_threshold:
            union(edge.left, edge.right)

    guarded = tuple(
        Evidence(group=find(item.group), observation=item.observation)
        for item in evidence
    )
    return select_mapping(
        candidates,
        guarded,
        min_groups=min_groups,
        min_margin=min_margin,
        reject_unmatched=reject_unmatched,
    )
