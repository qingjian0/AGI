import pytest

from agi_ai.residual_evidence import ResidualEvidence


def test_measured_and_guessed_separate():
    evidence = ResidualEvidence(5, 5)
    evidence.observe((1, 1), 3)
    evidence.observe((1, 2), 3)
    assert evidence.propose((2, 2)) == 3
    assert evidence.measured((2, 2)) is None
    assert evidence.propose((3, 2)) is None
    evidence.observe((2, 1), -2)
    assert evidence.propose((2, 2)) is None
    evidence.observe((2, 2), 0)
    assert evidence.propose((2, 2)) == 0


def test_conflict_and_validation():
    evidence = ResidualEvidence(2, 2)
    evidence.observe((0, 0), 1)
    with pytest.raises(TypeError):
        evidence.observed[(0, 0)] = 2
    evidence.observe((0, 0), 2)
    assert evidence.conflict and evidence.measured((0, 0)) is None
    assert evidence.propose((1, 1), min_support=1) is None
    with pytest.raises(ValueError):
        evidence.observe((True, 0), 1)
    with pytest.raises(ValueError):
        evidence.observe((0, 0), False)
    with pytest.raises(ValueError):
        evidence.propose((0, 0), min_support=0)
