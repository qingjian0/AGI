import pytest

from agi_ai.source_stability import PairwiseDependencyModel, ResolvedEvidenceEpisode


def episode(index: int, a: bool, b: bool, c: bool | None = None):
    channels = ("a", "b") if c is None else ("a", "b", "c")
    labels = (a, b) if c is None else (a, b, c)
    return ResolvedEvidenceEpisode(
        episode_id=f"episode-{index}",
        channel_ids=channels,
        correctness=labels,
        query_family="synthetic-binary",
        target_verified=True,
        verification_id=f"external-anchor-{index}",
        source_versions=(("a", "v1"), ("b", "v1")),
    )


def test_pairwise_model_detects_copied_correctness_pattern_with_shrinkage():
    rows = tuple(episode(i, value, value) for i, value in enumerate(
        (True, False) * 20
    ))
    model = PairwiseDependencyModel.fit(("a", "b", "c"), rows, prior_strength=10)
    assert model.correlation("a", "b") == pytest.approx(40 / 50)
    assert model.dependence("a", "b") == pytest.approx(0.8)
    assert model.dependence("a", "c") == 0.0
    assert model.dependence("b", "a") == model.dependence("a", "b")


def test_pairwise_model_keeps_negative_association_signed():
    rows = tuple(episode(i, value, not value) for i, value in enumerate(
        (True, False) * 20
    ))
    model = PairwiseDependencyModel.fit(("a", "b"), rows, prior_strength=10)
    assert model.correlation("a", "b") == pytest.approx(-0.8)
    assert model.dependence("a", "b") == pytest.approx(0.8)


def test_pairwise_model_uses_only_coobserved_channel_pairs():
    rows = (
        episode(0, True, True),
        episode(1, False, False),
        ResolvedEvidenceEpisode(
            episode_id="episode-c",
            channel_ids=("a", "c"),
            correctness=(True, False),
            query_family="synthetic-binary",
            target_verified=True,
            verification_id="external-anchor-c",
        ),
    )
    model = PairwiseDependencyModel.fit(("a", "b", "c"), rows, prior_strength=2)
    edge = next(e for e in model.edges if (e.left, e.right) == ("a", "c"))
    assert edge.observations == 1
    assert edge.weight == 0.0


def test_verified_episode_contract_rejects_ambiguous_labels():
    with pytest.raises(ValueError, match="independently verified"):
        ResolvedEvidenceEpisode(
            "unverified", ("a", "b"), (True, False), "family", False, "anchor"
        )
    with pytest.raises(ValueError, match="unique"):
        ResolvedEvidenceEpisode(
            "duplicate", ("a", "a"), (True, False), "family", True, "anchor"
        )


def test_fit_rejects_unknown_channels_and_invalid_budgets():
    rows = (episode(0, True, True),)
    with pytest.raises(ValueError, match="outside"):
        PairwiseDependencyModel.fit(("a",), rows)
    with pytest.raises(ValueError, match="prior_strength"):
        PairwiseDependencyModel.fit(("a", "b"), rows, prior_strength=0)
    with pytest.raises(ValueError, match="at least two"):
        PairwiseDependencyModel.fit(("a", "b"), rows, min_pair_observations=1)


def test_episode_records_versions_only_for_present_channels():
    with pytest.raises(ValueError, match="only refer to available"):
        ResolvedEvidenceEpisode(
            "bad-version", ("a",), (True,), "family", True, "anchor",
            source_versions=(("b", "v1"),),
        )



def test_delayed_anchor_detector_waits_for_independent_verification():
    from agi_ai.source_stability import AnchorOutcome, DelayedAnchorDriftMonitor

    monitor = DelayedAnchorDriftMonitor(0.74, sample_size=21, false_alarm_alpha=0.01)
    for index in range(21):
        monitor.submit(AnchorOutcome(
            episode_id=f"anchor-{index}",
            issued_tick=index + 1,
            verified_tick=index + 4,
            agreement=index < 10,
            anchor_id="external-independent-anchor",
            independently_grounded=True,
        ))
    assert monitor.pending_count == 21
    assert monitor.advance(23) is None
    assert monitor.verified_count == 20
    decision = monitor.advance(24)
    assert decision is not None
    assert decision.agreements == 10
    assert decision.p_value == pytest.approx(0.008803244046005167)
    assert decision.detected
    assert decision.tick == 24
    assert monitor.advance(25) == decision


def test_delayed_anchor_detector_does_not_alarm_on_ordinary_variation():
    from agi_ai.source_stability import AnchorOutcome, DelayedAnchorDriftMonitor

    monitor = DelayedAnchorDriftMonitor(0.74, sample_size=21, false_alarm_alpha=0.01)
    for index in range(21):
        monitor.submit(AnchorOutcome(
            episode_id=f"stable-{index}",
            issued_tick=index,
            verified_tick=index,
            agreement=index < 15,
            anchor_id="external-independent-anchor",
            independently_grounded=True,
        ))
    decision = monitor.advance(20)
    assert decision is not None
    assert decision.agreements == 15
    assert not decision.detected


def test_delayed_anchor_detector_rejects_copied_or_reused_anchor_records():
    from agi_ai.source_stability import AnchorOutcome, DelayedAnchorDriftMonitor

    with pytest.raises(ValueError, match="independently grounded"):
        AnchorOutcome("copied", 0, 1, True, "copied-source", False)
    monitor = DelayedAnchorDriftMonitor(0.74)
    record = AnchorOutcome("same", 0, 1, True, "anchor", True)
    monitor.submit(record)
    with pytest.raises(ValueError, match="duplicate"):
        monitor.submit(record)
    with pytest.raises(ValueError, match="monotonic"):
        monitor.advance(2)
        monitor.advance(1)



def test_dependency_guard_collapses_copied_channels_before_e317_voting():
    from agi_ai.numeric_cognition import Candidate, Evidence, Mapping, Observation, Query
    from agi_ai.source_stability import select_mapping_with_dependency_guard

    rows = tuple(
        episode(index, a, a, c)
        for index, (a, c) in enumerate(
            (a, c) for a in (True, False) for c in (True, False) for _ in range(10)
        )
    )
    model = PairwiseDependencyModel.fit(("a", "b", "c"), rows, prior_strength=10)
    first = Mapping(b"ab", (0, 1))
    second = Mapping(b"ab", (1, 0))
    candidates = (Candidate(first, 1, 1), Candidate(second, 1, 1))
    query = Query("+", ord("a"), ord("a"), 0)
    first_answer = Observation(query, ord("a"), 0)
    second_answer = Observation(query, ord("b"), 1)
    evidence = (
        Evidence("a", first_answer),
        Evidence("b", first_answer),
        Evidence("c", second_answer),
    )

    ordinary = __import__("agi_ai.numeric_cognition", fromlist=["select_mapping"]).select_mapping(
        candidates, evidence, min_groups=2, min_margin=1
    )
    guarded = select_mapping_with_dependency_guard(
        candidates, evidence, model, dependence_threshold=0.25,
        min_groups=2, min_margin=1,
    )
    assert ordinary.mapping == first
    assert guarded.mapping is None
    assert guarded.independent_groups == 2


def test_dependency_guard_fails_closed_for_unseen_or_unknown_channels():
    from agi_ai.numeric_cognition import Candidate, Evidence, Mapping, Observation, Query
    from agi_ai.source_stability import select_mapping_with_dependency_guard

    rows = (episode(0, True, True), episode(1, False, False))
    model = PairwiseDependencyModel.fit(("a", "b", "c"), rows, prior_strength=10)
    candidate = Candidate(Mapping(b"ab", (0, 1)), 1, 1)
    evidence = (Evidence("unregistered", Observation(Query("+", 97, 97, 0), 97, 0)),)
    result = select_mapping_with_dependency_guard((candidate,), evidence, model)
    assert result.mapping is None
    assert result.independent_groups == 0


def test_dependency_guard_validates_threshold():
    from agi_ai.numeric_cognition import Candidate, Mapping
    from agi_ai.source_stability import select_mapping_with_dependency_guard

    model = PairwiseDependencyModel.fit(
        ("a", "b"), (episode(0, True, True), episode(1, False, False))
    )
    candidate = Candidate(Mapping(b"ab", (0, 1)), 1, 1)
    with pytest.raises(ValueError, match="dependence_threshold"):
        select_mapping_with_dependency_guard((candidate,), (), model, dependence_threshold=1.1)
