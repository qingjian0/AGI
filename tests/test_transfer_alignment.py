import importlib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
m = importlib.import_module("agi_ai.transfer_alignment")


def test_permutation_and_rotations():
    rng = np.random.default_rng(41)
    d = 5
    a = np.linalg.qr(rng.normal(size=(d*d, 3)))[0]
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    perm = rng.permutation(d)
    b = a.reshape(d, d, 3)[perm].reshape(a.shape) @ rot
    aligned, recovered, discrepancy = m.align_left(a, b, d)
    assert np.array_equal(recovered, perm)
    assert np.allclose(aligned @ aligned.T, b @ b.T)
    assert discrepancy < 1e-12


def test_bad_basis_rejected():
    with pytest.raises(ValueError):
        m.align_left(np.ones((9, 2)), np.ones((9, 2)), 3)


def test_validation_selects_prediction():
    x = np.eye(4)
    y = np.array([1., 0., 0., 0.])
    selected, _, scores = m.choose_basis([(x, y, x, y)], {
        "good": x[:, :1], "bad": x[:, 1:2]})
    assert selected == "good"
    assert scores["bad"] > scores["good"]
