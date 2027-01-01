import importlib

import pytest

np = pytest.importorskip("numpy")
m = importlib.import_module("agi_ai.scaling_memory")


def test_sparse_latest_missing_and_update():
    a = m.SparseLatest.build([10, 2**40, 10], [7, 10, 13])
    assert a.read([10, 2**40, 9])[0].tolist() == [13, 10, -1]
    b = a.update([10, 9, 9], [8, 1, 3])
    assert a.read([10, 9])[0].tolist() == [13, -1]
    assert b.read([10, 9])[0].tolist() == [8, 3]
    assert not a.keys.flags.writeable


def test_jump_terminal_vs_missing():
    a = m.SparseLatest.build([1, 2, 8], [2, 99, 8])
    index = m.JumpIndex(a, 1024)
    assert index.endpoint([1, 2, 8, 3], 1)[0].tolist() == [2, 99, 8, -1]
    assert index.endpoint([1, 2, 8, 3], 2)[0].tolist() == [99, -1, 8, -1]
    assert index.endpoint([1, 2, 8, 3], 1024)[0].tolist() == [-1, -1, 8, -1]


def test_random_pointer_matches_dictionary():
    for seed in (13, 29, 47):
        rng = np.random.default_rng(seed)
        k, v = rng.integers(0, 100, (2, 500))
        d = dict(zip(k, v, strict=True))
        a = m.SparseLatest.build(k, v)
        index = m.JumpIndex(a, 256)
        q = np.arange(110)
        for hops in (1, 2, 3, 15, 64, 256):
            expected = q.tolist()
            for _ in range(hops):
                expected = [d.get(x, -1) for x in expected]
            assert index.endpoint(q, hops)[0].tolist() == expected


def test_invalid_and_empty():
    a = m.SparseLatest.build(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    assert a.read([0, 99])[0].tolist() == [-1, -1]
    assert m.JumpIndex(a, 1).endpoint([0], 1)[0].tolist() == [-1]
    with pytest.raises(ValueError):
        m.SparseLatest.build([-1], [0])
    with pytest.raises(ValueError):
        m.SparseLatest.build([1.5], [1])
