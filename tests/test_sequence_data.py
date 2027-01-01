import random

import pytest

torch = pytest.importorskip("torch")
from agi_ai.sequence_data import HELD_FUNCTIONS, TRAIN_FUNCTIONS, SequenceData, _semantic


def test_real_calls_pair_balanced():
    for family in TRAIN_FUNCTIONS + HELD_FUNCTIONS:
        pair = _semantic(family, random.Random(19))
        assert {a for _, a in pair} == {b"0", b"1"}
        assert pair[0][0] != pair[1][0]
    assert set(TRAIN_FUNCTIONS).isdisjoint(HELD_FUNCTIONS)


def test_batch_disjoint_context_and_masks():
    data = SequenceData(3, 64)
    assert set(data.manifest()["held_modules"]).isdisjoint(data.manifest()["train_modules"])
    for split in ("train", "held"):
        for task in ("language", "semantic", "memory", "correction"):
            x,y,m = data.batch(task, split, 4)
            assert x.shape == y.shape == m.shape == (4,64)
            assert m.dtype == torch.bool
            assert m.sum() == (256 if task == "language" else 4)
    _, y, m = data.batch("semantic", "held", 8)
    assert sorted(y[m].tolist()) == [48]*4 + [49]*4
    with pytest.raises(ValueError):
        data.batch("semantic", batch_size=3)


def test_correction_no_last_value_shortcut():
    from agi_ai.sequence_data import _memory

    rng = random.Random(55)
    matches = 0
    for _ in range(200):
        prompt, answer = _memory(rng, correction=True)
        raw = prompt.decode()
        entries = raw[:-1].split(";")
        query = entries.pop()
        records = dict(entry.split("=") for entry in entries)
        assert answer.decode() == records[query]
        matches += entries[-1].endswith(answer.decode())
    assert 0 < matches < 100
