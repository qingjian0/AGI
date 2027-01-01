import math

from agi_ai.bounded_context import ContextCounts, ContextPredictor, context_code


def test_context_tags_and_eviction():
    m = ContextCounts(1, 1, 2)
    first = context_code(b"ab", 1)
    other = context_code(b"ab", 2)
    assert first != other
    m.write(first, 7)
    assert m.probability(first, 7, .1) > .1
    m.write(other, 8)
    assert m.evictions == 1
    assert m.probability(first, 7, .1) == .1
    assert m.probability(other, 7, .1) < .1


def test_bounded_and_normalized():
    m = ContextCounts(4, 2, 3)
    size = m.payload_bytes
    for repeat in range(100):
        m.write(7, 33)
        m.write(7, repeat)
    assert m.decrements > 0 and m.payload_bytes == size
    probs = [m.probability(7, v, 1/256) for v in range(256)]
    assert min(probs) > 0 and math.isclose(sum(probs), 1)
    assert probs[33] == max(probs)


def test_frozen_held_out_no_update():
    p = ContextPredictor(ContextCounts(16, 2, 4))
    p.process(b"abcabcabc", score=False)
    key = (p.total, p.table.clock, p.table.keys.tolist(), p.table.counts.tolist())
    a = p.process(b"abcabc", update=False)
    b = p.process(b"abcabc", update=False)
    assert a == b
    assert key == (p.total, p.table.clock, p.table.keys.tolist(), p.table.counts.tolist())
    assert math.isclose(sum(p.probability(b"abca", v) for v in range(256)), 1)


def test_partition_protects_short_context():
    from agi_ai.bounded_context import PartitionedCounts

    m = PartitionedCounts(8, 2)
    assert m.payload_bytes == ContextCounts(4, 2, 2).payload_bytes
    key = context_code(b"a", 1)
    m.write(key, 7)
    initial = m.probability(key, 7, 1/256)
    for i in range(100):
        m.write(context_code(bytes([i, 0, 0, 0]), 4), i)
    assert m.probability(key, 7, 1/256) == initial


def test_hybrid_dense_context_is_exact():
    from agi_ai.bounded_context import HybridCounts

    m = HybridCounts(2)
    key = context_code(b"a", 1)
    for i in range(100):
        m.write(key, i)
    assert math.isclose(m.probability(key, 7, .01), (1+.02)/102)
    assert math.isclose(sum(m.probability(key, v, 1/256) for v in range(256)), 1)
