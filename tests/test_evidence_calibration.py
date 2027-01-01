from agi_ai.evidence_calibration import EvidenceCalibration
from agi_ai.numeric_cognition import Candidate, Evidence, Mapping, Observation, Query


def test_joint_pattern_counts_correlated_votes_once_in_likelihood():
    model = EvidenceCalibration.fit(("a", "b", "c"), ((True, True, True),) * 80
                                    + ((False, False, False),) * 20)
    assert 0.79 < model.posterior((True, True, True)) < 0.81
    assert model.posterior((True, True, True), independent=True) > 0.98
    assert abs(model.posterior((False, False, False)) + model.posterior((True, True, True)) - 1) < 1e-12


def test_selection_rejects_unmatched_and_duplicate_channels():
    a, b = Mapping(b"01", (0, 1)), Mapping(b"01", (1, 0))
    candidates = (Candidate(a, 0, 0), Candidate(b, 0, 0))
    model = EvidenceCalibration.fit(("a", "b"), ((True, True),) * 100)
    q = Query("+", ord("0"), ord("0"), 0)
    obs = Observation(q, *a.predict(q))
    inputs = (Evidence("a", obs), Evidence("b", obs))
    assert model.select(candidates, inputs) == a
    assert model.select(candidates, inputs[::-1]) == a
    assert model.select(candidates, (inputs[0], inputs[0])) is None
    assert model.select(candidates, inputs[:1]) is None
    assert model.select(candidates, (inputs[0], Evidence("b", Observation(q, 255, 0)))) is None


def test_no_verified_history_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        EvidenceCalibration.fit(("a",), ())
