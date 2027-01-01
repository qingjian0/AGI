from collections import Counter

import pytest

torch = pytest.importorskip("torch")
from agi_ai.retention import ReplayMemory
from agi_ai.unified import SuffixMemory


@pytest.mark.parametrize("policy", ["gain", "random", "frequency", "diverse"])
def test_bounded(policy):
    rows = [bytes([i]) * 9 for i in range(10)] * 2
    m = ReplayMemory(rows, 8, policy, 7)
    assert m.records == ReplayMemory(rows, 8, policy, 7).records
    assert len(m.records) == 72
    assert Counter(m.replay()) <= Counter(rows)
    v = torch.tensor([list(w[:8]) for w in rows])
    assert torch.equal(m.read(v), SuffixMemory(m.replay()).read(v))
    assert m.short == {}
    extra = [b"x" * 9] * 4
    after = ReplayMemory([*m.replay(), *extra], 8, policy)
    assert Counter(after.replay()) <= Counter([*m.replay(), *extra])


def test_invalid():
    for records, n in [([], 2), ([b"bad"], 2), ([bytes(9)], 0)]:
        with pytest.raises(ValueError):
            ReplayMemory(records, n)
