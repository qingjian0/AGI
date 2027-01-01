import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from experiments.structure_memory.run import MemoryReader
from experiments.structure_reader.run import dataset


def test_soft_write_matches_discrete_core():
    torch.manual_seed(4)
    model = MemoryReader()
    digits = torch.randint(10, (3, 4))
    slots = F.one_hot(digits, 10).float().requires_grad_()
    keys = torch.arange(128, 132).expand(3, -1)
    discrete = model.core.encode(torch.stack((keys, digits), dim=-1))
    soft = model.write_slots(slots)
    torch.testing.assert_close(soft, discrete, atol=1e-6, rtol=1e-5)
    soft.square().sum().backward()
    assert slots.grad is not None and torch.isfinite(slots.grad).all()


def test_reader_gradient_reaches_shared_core():
    torch.set_num_threads(1)
    ids, digits, roles, labels = dataset(4, 8, "branch")
    model = MemoryReader()
    pointers, logits = model(ids, digits)
    loss = F.cross_entropy(pointers.flatten(0, 1), roles.flatten()) + F.cross_entropy(
        logits, labels
    )
    loss.backward()
    assert model.core.embedding.weight.grad is not None
    assert model.reader.pointer.weight.grad is not None
