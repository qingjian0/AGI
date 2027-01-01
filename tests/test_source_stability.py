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
