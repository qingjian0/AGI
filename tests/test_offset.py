from random import Random

import pytest

torch = pytest.importorskip("torch")
from agi_ai.offset_memory import OffsetMemory
from agi_ai.unified import SuffixMemory


@pytest.mark.parametrize("support", [1, 2, 4, 8, 10000])
def test_frequency_against_dictionary(support):
    rng = Random(44)
    data = rng.randbytes(140)
    rows = [data[i : i + 9] for i in range(120)] + [bytes(9)] * 4 + [bytes([255]) * 9] * 8
    base = SuffixMemory(rows)
    base.counts = {k: c for k, c in base.counts.items() if not k or sum(c.values()) >= support}
    store = OffsetMemory(rows, support)
    v = torch.tensor([list(r[:8]) for r in rows])
    assert len(store.data) < 9 * len(rows)
    assert torch.equal(store.read(v), base.read(v))
    if support > 8:
        assert len(store) == 0


def test_offset_width_and_boundaries():
    rows = [i.to_bytes(8, "little") + b"x" for i in range(7500)]
    store = OffsetMemory(rows)
    assert store.offsets.itemsize >= 4
    assert store.get(rows[-1][:8]) == {120: 1}
    with pytest.raises(ValueError):
        OffsetMemory([])
    with pytest.raises(ValueError):
        OffsetMemory(rows, 0)
