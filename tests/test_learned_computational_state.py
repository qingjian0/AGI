import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from experiments.learned_computational_state.run import ByteExecutor, encode, make


def test_examples_noncopy_and_counterfactual():
    rows = make(random.Random(909), 8, 2, "sum", set(), True)
    for (p, y), (q, z) in zip(rows[::2], rows[1::2], strict=True):
        assert sorted(p) == sorted(q) and y != z
        assert set(y) - set(p) - {10}
        assert set(z) - set(q) - {10}


def test_executor_shapes_and_free_answer_length():
    rows = make(random.Random(42), 2, 2, "sum", set(), False)
    x, y = encode(rows)
    torch.manual_seed(1)
    model = ByteExecutor(True)
    assert model(x, y).shape == (*y.shape, 257)
    generated = model.generate(x, limit=3)
    assert len(generated) == len(x) and all(len(v) <= 3 for v in generated)
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in ByteExecutor(False).parameters()
    )
