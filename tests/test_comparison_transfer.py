import pytest

torch = pytest.importorskip("torch")

from experiments.comparison_transfer.run import GT, ComparisonModel, make_data
from experiments.structure_reader.run import TOKEN_IDS


def test_paired_comparisons():
    for held in (False, True):
        ids, digits, roles, labels = make_data(12, 16, held)
        assert torch.equal(labels[::2], 1 - labels[1::2])
        assert (digits.gather(1, roles) >= 0).all()
        assert (ids[::2] == TOKEN_IDS["<"]).any(1).all()
        assert (ids[1::2] == GT).any(1).all()


def test_comparison_model_shape():
    torch.set_num_threads(1)
    ids, digits, _, _ = make_data(19, 4, True)
    p, z = ComparisonModel(True)(ids, digits)
    assert p.shape == (8, 4, ids.size(1))
    assert z.shape == (8, 2)
