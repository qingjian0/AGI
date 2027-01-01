import importlib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
m = importlib.import_module("agi_ai.task_permutation")


def test_recovers_exact_task_permutation():
    rng = np.random.default_rng(13)
    d, k = 8, 3
    src = np.linalg.qr(rng.normal(size=(d*d, k)))[0]
    perm = rng.permutation(d)
    target = src.reshape(d,d,k)[perm].reshape(src.shape) @ rng.normal(size=k)
    def observe(a, b):
        assert np.all(np.isin(a, (-1, 1)))
        assert np.all(np.isin(b, (-1, 1)))
        return np.outer(a,b).ravel() @ target
    result = m.align_task(src, d, observe, rng, rounds=3)
    assert np.array_equal(perm, result.permutation)
    assert len(result.responses) == 8+3*(d+1)


def test_aggregate_nonidentifiable():
    src = np.array([[1.,0.], [0.,1.], [-1.,0.], [0.,-1.]])
    with pytest.raises(ValueError, match="not identifiable"):
        m.align_task(src, 2, lambda a,b: 0, np.random.default_rng(13))
