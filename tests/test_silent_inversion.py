"""Regression: identical observations cannot resolve an ungrounded inversion."""
from pathlib import Path
from runpy import run_path


def test_silent_inversion_and_independent_anchor():
    script = Path(__file__).parents[1] / "experiments/evidence_calibration/silent_inversion.py"
    result = run_path(str(script))["run"]()
    assert result["equal_visible_trace"]
    for metrics in result["metrics"].values():
        assert metrics["coverage_both"] == 1.0
        assert metrics["conditional_wrong"] == [0.2, 0.8]
    anchor = result["anchor"]
    assert anchor["healthy_agreement"] == 0.74
    assert anchor["inverted_agreement"] == 0.26
    assert anchor["copied_anchor_agreement"] == [1.0, 1.0]
    assert anchor["decision_tick"] == 24
    assert anchor["false_alarm_probability"] < 0.009
    assert anchor["detection_probability"] > 0.991
