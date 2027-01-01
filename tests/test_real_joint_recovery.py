import pytest

from agi_ai.real_joint_recovery import RetentionWeight


def test_feedback_bounds_and_direction():
    c = RetentionWeight(2.)
    assert c.observe(2.) == .25
    for _ in range(100):
        c.observe(10.)
    assert c.weight == 2.
    for _ in range(100):
        c.observe(0.)
    assert c.weight == .25


def test_feedback_rejects_nonfinite():
    with pytest.raises(ValueError):
        RetentionWeight(float("inf"))
    with pytest.raises(ValueError):
        RetentionWeight(2.).observe(float("nan"))
