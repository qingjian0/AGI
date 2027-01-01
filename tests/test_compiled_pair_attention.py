import pytest

torch = pytest.importorskip("torch")

from agi_ai.compiled_pair_attention import LatestPairs
from agi_ai.pair_memory import read_pairs


@pytest.mark.parametrize("width", [4, 24])
def test_repeated_soft_read_and_gradients(width):
    torch.manual_seed(91)
    emb = torch.randn(31, width, dtype=torch.float64, requires_grad=True)
    query = torch.randn(5, 7, width, dtype=torch.float64, requires_grad=True)
    pairs = torch.randint(31, (5, 91, 2))
    # Ragged compact groups; the original slot count remains fixed.
    pairs[0, :, 0] %= 3
    index = LatestPairs.compile(pairs, 31, 31)
    expected = torch.stack([read_pairs(emb, pairs, q, 31, latest_only=True)
                            for q in query.unbind(1)], 1)
    actual = index.read(emb, query)
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert torch.allclose(index.read(emb, query[:, 0]), expected[:, 0],
                          atol=1e-12, rtol=1e-12)
    dx = torch.autograd.grad(expected.square().sum(), (emb, query))
    dy = torch.autograd.grad(actual.square().sum(), (emb, query))
    assert all(torch.allclose(a, b, atol=1e-10, rtol=1e-10)
               for a, b in zip(dx, dy, strict=True))


def test_rejects_invalid_pairs_and_temperature():
    pairs = torch.tensor([[[0, 1], [0, 2], [1, 3]]])
    index = LatestPairs.compile(pairs, 4, 4)
    assert index.keys.tolist() == [[0, 1]]
    assert index.values.tolist() == [[2, 3]]
    assert index.payload_bytes == 34
    with pytest.raises(ValueError):
        LatestPairs.compile(pairs - 1, 4, 4)
    with pytest.raises(ValueError):
        index.read(torch.eye(4), torch.ones(1, 4), float("nan"))


def test_sparse_alphabet_uses_sort_and_last_write():
    pairs = torch.tensor([[[999, 1], [2, 2], [999, 3]]])
    index = LatestPairs.compile(pairs, 1000, 4)
    assert index.keys.tolist() == [[2, 999]]
    assert index.values.tolist() == [[2, 3]]
