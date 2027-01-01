import pytest

np = pytest.importorskip("numpy")

from agi_ai.adaptive_memory import AdaptiveMemory


def test_demonstrations_choose_opposite_slot_heads():
    model = AdaptiveMemory(slots=4)
    model.weights[:] = [[6, 5, -6, -5], [-6, -5, 6, 5]]
    records = np.array([[[1, 10], [2, 20], [1, 11], [2, 21]]])
    q = np.array([[1, 2]])
    assert model.predict(records, q, np.array([[10]])).item() == 20
    assert model.predict(records, q, np.array([[11]])).item() == 21
    with pytest.raises(ValueError, match="missing raw-byte"):
        model.predict(records, np.array([[1, 3]]), np.array([[10]]))


def test_grad_updates_and_finite():
    model = AdaptiveMemory(slots=4, seed=3)
    records = np.array([[[1, 10], [2, 20], [1, 11], [2, 21]]])
    q = np.array([[1, 2]])
    labels = np.array([[10, 20]])
    before = model.weights.copy()
    assert np.isfinite(model.train_step(records, q, labels, 1))
    assert not np.array_equal(model.weights, before)


def fixture():
    return (
        np.array([[[7, 22], [8, 32], [7, 21], [8, 31]], [[9, 5], [6, 4], [9, 3], [6, 2]]]),
        np.array([[7, 8], [9, 6]]),
        np.array([[22, 32], [3, 2]]),
    )


def test_adaptive_gradient():
    records, queries, labels = fixture()
    m = AdaptiveMemory(slots=4, seed=4)

    def loss():
        _, p, _, _, g, _ = m.forward(records, queries, labels, 1)
        return -np.log((g * p[:, -1]).sum(1)).mean()

    w0 = m.weights.copy()
    b0 = m.log_beta
    m.train_step(records, queries, labels, 1, lr=1e-4)
    gw = (w0 - m.weights) / 1e-4
    gb = (b0 - m.log_beta) / 1e-4
    m.weights = w0.copy()
    m.log_beta = b0
    for i in range(2):
        for j in range(4):
            m.weights[i, j] += 1e-5
            plus = loss()
            m.weights[i, j] -= 2e-5
            minus = loss()
            m.weights[i, j] += 1e-5
            assert abs(gw[i, j] - (plus - minus) / 2e-5) < 1e-7
    m.log_beta = b0 + 1e-5
    plus = loss()
    m.log_beta = b0 - 1e-5
    minus = loss()
    assert abs(gb - (plus - minus) / 2e-5) < 1e-7


def test_adaptive_byte_permutation():
    records, queries, labels = fixture()
    m = AdaptiveMemory(slots=4, seed=4)
    p = m.predict(records, queries, labels[:, :1])
    assert np.array_equal(m.predict(records + 100, queries + 100, labels[:, :1] + 100), p + 100)


def test_adaptive_no_answer_leak():
    records, queries, labels = fixture()
    m = AdaptiveMemory(slots=4, seed=4)
    f = m.forward(records, queries, labels, 1)
    y = labels.copy()
    y[:, -1] = 255
    g = m.forward(records, queries, y, 1)
    assert np.array_equal(f[-1], g[-1])
