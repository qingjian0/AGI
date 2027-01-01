import pytest

torch = pytest.importorskip("torch")

from agi_ai.core import Core
from agi_ai.writer_core import WriterCore
from experiments.equal_active.run import EqualActiveCore


def test_fixed_and_routed_match_for_first_task():
    torch.manual_seed(5)
    fixed = EqualActiveCore(24, "fixed")
    routed = EqualActiveCore(24, "routed")
    routed.load_state_dict(fixed.state_dict())
    pairs = torch.randint(256, (2, 5, 2))
    expected = fixed.encode(pairs)
    for task in range(3):
        fixed.task = task
        assert torch.equal(expected, fixed.encode(pairs))
    routed.task = 0
    fixed.task = 0
    assert torch.equal(fixed.encode(pairs), routed.encode(pairs))
    routed.task = 1
    assert not torch.allclose(fixed.encode(pairs), routed.encode(pairs))


def test_base_writer_matches_core_and_task_writer_is_selective():
    torch.manual_seed(5)
    model = WriterCore(24, "base")
    reference = Core(24)
    reference.load_state_dict({k: v for k, v in model.state_dict().items()
                               if not k.startswith(("extra_write.", "extra_score."))})
    pairs = torch.randint(256, (2, 5, 2))
    assert torch.allclose(model.encode(pairs), reference.encode(pairs))
    model.mode = "task"
    model.task = 1
    model.encode(pairs).square().sum().backward()
    assert model.extra_write[0].weight.grad is not None
    assert model.extra_write[1].weight.grad is None
    assert model.write.weight.grad is None
