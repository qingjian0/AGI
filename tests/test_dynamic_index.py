import pytest

np = pytest.importorskip("numpy")

from agi_ai.dynamic_index import DynamicIndex


def direct(edge, node, hops):
    for _ in range(hops):
        if node < 0:
            break
        node = int(edge[node])
    return node


def test_mutating_missing_insertions_and_cycles():
    m = DynamicIndex([1, 2, -1, 3])
    assert m.endpoint(0, 2) == 2
    assert m.endpoint(0, 3) == -1
    assert m.endpoint(0, 4096) == -1
    m.write(2, 0)
    assert m.endpoint(0, 4096) == 1
    assert m.walk(0, 10) == (None, 3, "cycle")
    m.write(2, 3)
    assert m.walk(0, 10) == (3, 3, "terminal")
    assert m.endpoint(0, 4096) == 3
    m.write(1, -1)
    assert m.walk(0, 10) == (None, 1, "missing")
    assert m.endpoint(0, 4096) == -1


def test_random_interleaved_exactness():
    rng = np.random.default_rng(29)
    edge = rng.integers(-1, 64, 64)
    m = DynamicIndex(edge)
    for i in range(256):
        k, v = rng.integers(64), rng.integers(-1, 64)
        edge[k] = v
        m.write(k, v)
        for q in rng.integers(64, size=8):
            hops = int(rng.integers(1, 257))
            assert m.endpoint(q, hops) == direct(edge, q, hops)
    assert m.invalidated > 0


def test_noop_and_validation():
    m = DynamicIndex([1, 0])
    assert m.endpoint(0, 10) == 0
    size = len(m.cache)
    m.write(0, 1)
    assert len(m.cache) == size
    assert m.invalidated == 0
    assert m.walk(0, 1) == (None, 1, "horizon")
    for bad in (-1, 2, 0.5):
        with pytest.raises(ValueError):
            m.endpoint(bad, 1)
    with pytest.raises(ValueError):
        m.endpoint(0, -1)
    with pytest.raises(ValueError):
        m.write(0, 2)


def test_capped_index_falls_back_without_stale_results():
    m = DynamicIndex(np.roll(np.arange(64), -1), max_cached=8)
    assert np.array_equal(m.endpoint_batch([0, 1, 2], 256), [0, 1, 2])
    assert m.fallbacks == 1
    assert m.cache_disabled and not m.cache and not m.parents
    m.write(1, -1)
    assert np.array_equal(m.endpoint_batch([0, 1, 2], 256), [-1, -1, -1])
    assert m.fallbacks == 1
