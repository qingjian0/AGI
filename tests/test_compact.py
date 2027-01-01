from random import Random

import pytest

torch = pytest.importorskip("torch")
from agi_ai.compact import CompactMemory
from agi_ai.unified import SuffixMemory


def test_binary_boundaries_and_duplicates():
    rng = Random(197)
    rows = [rng.randbytes(9) for _ in range(100)] + [bytes(9), bytes([255]) * 9] * 3
    a, b = SuffixMemory(rows), CompactMemory(rows)
    for key, c in a.counts.items():
        assert b.counts.get(key) == c
    assert b.get(bytes(9)) is None
    v = torch.tensor([list(w[:8]) for w in rows] + [list(rng.randbytes(8)) for _ in range(30)])
    assert torch.equal(a.read(v), b.read(v))
    assert b.read(v[:0]).shape == (0, 256)


@pytest.mark.parametrize("windows", [[], [b"bad"], [bytearray(9)]])
def test_invalid_windows(windows):
    with pytest.raises(ValueError):
        CompactMemory(windows)
