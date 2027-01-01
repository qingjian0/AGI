import pytest

torch = pytest.importorskip("torch")

from torch.nn import functional as F

from agi_ai.pair_memory import read_pairs


def test_reads_values_and_accumulates_duplicate_values():
    embedding = torch.eye(4, requires_grad=True)
    pairs = torch.tensor([[[0, 2], [1, 2], [2, 1]]])
    probabilities = read_pairs(embedding, pairs, embedding[0:1], 4)
    assert probabilities.argmax(-1).item() == 2
    assert torch.allclose(probabilities.sum(-1), torch.ones(1))
    probabilities[:, 1].sum().backward()
    assert torch.isfinite(embedding.grad).all()


def test_invalid_empty_memory():
    with pytest.raises(ValueError):
        read_pairs(F.normalize(torch.rand(4, 3), dim=-1),
                   torch.empty(2, 0, 2, dtype=torch.long), torch.rand(2, 3), 4)


def test_latest_masks_overwritten_keys():
    embedding = torch.eye(4)
    pairs = torch.tensor([[[0, 1], [2, 1], [0, 3]]])
    probabilities = read_pairs(embedding, pairs, embedding[0:1], 4, latest_only=True)
    assert probabilities.argmax(-1).item() == 3
    assert probabilities[0, 0] == 0


def test_exact_lookup_handles_missing_and_overwritten_keys():
    from agi_ai.pair_memory import lookup_latest

    pairs = torch.tensor([[[0, 1], [2, 1], [0, 3]], [[0, 1], [2, 1], [0, 3]]])
    values, found = lookup_latest(pairs, torch.tensor([0, 9]))
    assert values.tolist() == [3, -1]
    assert found.tolist() == [True, False]
    values, found = lookup_latest(pairs[:, :0], torch.tensor([0, 9]))
    assert values.tolist() == [-1, -1]
    assert not found.any()
