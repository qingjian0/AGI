import pytest

torch = pytest.importorskip("torch")

from experiments.structure_reader.constraints import constrained
from experiments.structure_reader.run import Reader, dataset
from experiments.structure_reader.transfer import combine


def test_generated_roles_and_labels():
    for style in (False, True, "branch"):
        _ids, digits, roles, labels = dataset(19, 32, style)
        values = digits.gather(1, roles)
        assert (values >= 0).all()
        x, threshold, left, right = values.unbind(1)
        assert torch.equal(torch.where(x < threshold, left, right) % 2, labels)
        assert (roles.sort(1).values.diff(dim=1) > 0).all()


def test_combined_and_constrained_shapes():
    torch.set_num_threads(1)
    data = combine([dataset(11, 8, False), dataset(12, 8, True)])
    logits, predictions = Reader()(data[0], data[1])
    assert logits.shape == (16, 4, data[0].size(1))
    assert predictions.shape == (16, 2)
    result = constrained(Reader(), data)
    assert result["n"] == 16
