import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
spec = importlib.util.spec_from_file_location(
    "noise_dependence", Path(__file__).resolve().parents[1] / "experiments/noise_dependence/run.py"
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_confidence_bound_and_closed_fallback():
    assert study.upper_bound(np.array([512]), 512)[0] == 1
    assert study.disagreement_upper(np.array([512]), 512)[0] == 0.5
    assert study.threshold(np.array([0.5]), 64)[0] == 65
    p = np.array([0.05])
    k = study.threshold(p, 64)[0]
    assert 32 < k <= 64
    assert study.binom.sf(k - 1, 64, 0.05) <= 0.008 / 93
    assert np.ceil(64 * 0.05 * 93 / 0.008) > 64
