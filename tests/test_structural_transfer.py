import pytest

np = pytest.importorskip("numpy")


def test_ridge_dual_identity():
    from agi_ai.structural_transfer import ridge

    rng = np.random.default_rng(9)
    x, y = rng.normal(size=(8, 20)), rng.normal(size=8)
    expected = np.linalg.solve(x.T @ x + np.eye(20), x.T @ y)
    assert np.allclose(ridge(x, y), expected)


def test_learns_span_and_new_law_without_target_labels():
    from agi_ai.structural_transfer import adapt, learn_shared, relation_features

    rng = np.random.default_rng(12)
    basis = np.linalg.qr(rng.normal(size=(12, 3)))[0]
    tasks = []
    for _ in range(12):
        x = rng.normal(size=(200, 12))
        tasks.append((x, x @ basis @ rng.normal(size=3)))
    learned, _ = learn_shared(tasks, 3, penalty=1e-8)
    assert np.allclose(basis @ basis.T, learned @ learned.T, atol=1e-8)
    y = rng.normal(size=3)
    x = rng.normal(size=(8, 12))
    w = adapt(x, x @ basis @ y, learned, penalty=1e-8)
    assert np.allclose(w, basis @ y, atol=1e-8)
    assert relation_features(np.ones((2, 3)), np.ones((2, 4))).shape == (2, 12)


def test_support_only_selection_returns_finite_law():
    from agi_ai.structural_transfer import select_transfer

    rng = np.random.default_rng(13)
    basis = np.linalg.qr(rng.normal(size=(20, 3)))[0]
    x = rng.normal(size=(35, 20))
    truth = basis @ rng.normal(size=3)
    w, selected = select_transfer(x, x @ truth, basis)
    assert selected in ("raw", "hard", "soft")
    assert np.isfinite(w).all()
    assert np.mean((x @ (w-truth))**2) < .03
