import pytest

np = pytest.importorskip("numpy")

from agi_ai.latent_switch import FlatModel, SegmentModel, design


def test_suffix_partition():
    s, p = design(12)
    np.testing.assert_allclose(s.sum(1), 1)
    assert p[0].sum() == 0
    np.testing.assert_allclose(p[1:].sum(1), 1)
    assert (np.tril(s, -1) == 0).all()


@pytest.mark.parametrize("factory", [FlatModel, SegmentModel])
def test_finite_difference(factory):
    r = np.random.default_rng(3).integers(2, size=(4, 12, 5)).astype(float)
    q = np.random.default_rng(4).integers(2, size=(4, 4)).astype(float)
    y = np.array([0.0, 1.0, 0.0, 1.0])
    m = factory(7, 8)
    g = m.gradients(r, q, y)

    def loss():
        p, _ = m.predict(r, q)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

    for a, b in zip(m.params, g, strict=True):
        i = (0,) * a.ndim
        a[i] += 1e-5
        plus = loss()
        a[i] -= 2e-5
        minus = loss()
        a[i] += 1e-5
        assert abs((plus - minus) / 2e-5 - b[i]) < 1e-6


def test_predictions_only_records_query():
    m = SegmentModel(3)
    r = np.zeros((2, 12, 5))
    q = np.zeros((2, 4))
    p, g = m.predict(r, q)
    assert p.shape == (2,) and g.shape == (2, 12)
    np.testing.assert_allclose(g.sum(1), 1)
    with pytest.raises(ValueError):
        m.predict(r[:, :11], q)


def test_hidden_query_and_analytic_posterior():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "latent_switch_study",
        Path(__file__).resolve().parents[1] / "experiments/latent_switch/run.py",
    )
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    r, q, _y, q2, _y2, _cut = study.episodes(np.random.default_rng(8), 128, study.HELD)
    assert not (r[..., :4] == q[:, None]).all(-1).any()
    assert not (r[..., :4] == q2[:, None]).all(-1).any()
    prediction, posterior = study.analytic(r, q, study.BROAD, "latent_posterior")
    assert np.isfinite(prediction).all()
    np.testing.assert_allclose(posterior.sum(1), 1)
