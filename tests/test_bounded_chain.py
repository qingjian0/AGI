import pytest

from agi_ai.bounded_chain import ChainMemory


def test_full_chain_and_cycle():
    m = ChainMemory()
    for i in range(128):
        m.write(i, min(i + 1, 127))
    assert m.walk(0, 0) == (127, 127)
    assert m.walk(0, 1) is None
    m.write(127, 0)
    assert m.walk(0, 0) is None


@pytest.mark.parametrize("votes", [1, 3, 5, 9])
def test_window(votes):
    m = ChainMemory(votes)
    for value in [5] * votes + [6] * votes:
        m.write(133, value)
    assert m.walk(5, 1) is None
    for _ in range(votes // 2 + 1):
        m.write(134, 6)
    assert m.walk(5, 1) == (6, 1)
    assert len(m.data) == 256 * votes
    with pytest.raises(ValueError):
        m.write(-1, 2)


def test_change_override():
    m = ChainMemory(9)
    for value in [4] * 6 + [7] * 3:
        m.write(7, value)
    assert m.walk(7, 0) is None
    assert m.walk(7, 0, detect_change=True) == (7, 0)
