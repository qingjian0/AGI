import pytest

torch = pytest.importorskip("torch")

from experiments.partitioned_core.run import RoutedCore


def test_shared_matches_core():
    from agi_ai.core import Core

    torch.manual_seed(2)
    model = RoutedCore(24)
    reference = Core(24)
    reference.load_state_dict(model.state_dict())
    pairs = torch.randint(256, (3, 7, 2))
    assert torch.allclose(model.encode(pairs), reference.encode(pairs))
    assert torch.allclose(model.lookup(model.encode(pairs), pairs[:, 0, 0], 2),
                          reference.lookup(reference.encode(pairs), pairs[:, 0, 0], 2))


def test_routed_state_is_task_conditioned_and_differentiable():
    model = RoutedCore(24, partitioned=True)
    pairs = torch.randint(256, (3, 7, 2))
    model.task = 0
    state = model.encode(pairs)
    assert state.shape == (3, 12, 12)
    logits = model.lookup(state, pairs[:, 0, 0], 2)
    logits.square().mean().backward()
    assert model.embedding.weight.grad is not None
    model.task = 1
    assert not torch.allclose(state, model.encode(pairs))
