"""Static dual geometry and memory regression."""

import pytest

np = pytest.importorskip("numpy")
from agi_ai.dual_writer import (
    dual_directions,
    encode,
    geometry_routes,
    lookup,
    normalize,
)


def test_dual_exact_overwrite():
    e = normalize(np.random.default_rng(4).normal(size=(16, 8))).astype(np.float32)
    r = geometry_routes(e, 4)
    dual = dual_directions(e, r)
    for bank in range(4):
        i = np.flatnonzero(r == bank)
        assert np.allclose(e[i] @ dual[i].T, np.eye(len(i)), atol=1e-6)
    keys = np.array([list(range(16)) + list(range(16))])
    values = np.array([list(range(16)) + list(np.roll(np.arange(16), -1))])
    state = encode(e, r, keys, values, np.ones(16, np.float32), dual)
    for depth in [1, 8, 32]:
        for q in range(16):
            assert lookup(e, r, state, np.array([q]), depth).item() == (q + depth) % 16


def test_rank_deficient_failure():
    e = np.ones((4, 2), np.float32)
    routes = np.zeros(4, dtype=np.uint8)
    with pytest.raises(ValueError, match="rank-deficient"):
        dual_directions(e, routes)
    assert np.isfinite(dual_directions(e, routes, 0.1)).all()
