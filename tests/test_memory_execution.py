"""Causal, information-matched latent execution reads."""
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from experiments.memory_execution.model import ExecutionMemory
from experiments.memory_execution.run import noncopy, pairs


@pytest.mark.parametrize("adaptive", [False, True])
def test_causality_and_mask(adaptive):
    torch.manual_seed(7)
    model = ExecutionMemory(width=8, adaptive=adaptive).double()
    a = torch.tensor([[1,2,3,4,5]])
    b = torch.tensor([[1,2,3,8,9]])
    torch.testing.assert_close(model(a)[:,:3], model(b)[:,:3])
    holes = torch.tensor([[True,False,True,False,True]])
    masked = model(a,mask=holes)
    torch.testing.assert_close(masked[holes],model(a[holes][None])[0])
    assert torch.count_nonzero(masked[~holes])==0


def test_same_parameters_gradient_and_distinct_transition():
    torch.manual_seed(2)
    fixed=ExecutionMemory(width=8,adaptive=False)
    tied=ExecutionMemory(width=8,adaptive=True)
    tied.load_state_dict(fixed.state_dict())
    assert sum(p.numel() for p in fixed.parameters()) == sum(p.numel() for p in tied.parameters())
    ids=torch.tensor([[1,2,3,4]])
    assert not torch.allclose(fixed(ids),tied(ids))
    for model in (fixed,tied):
        loss=model(ids).square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_same_multiset_unseen_digits_and_disjoint_panels():
    hold=pairs(random.Random(1),"composition",5)
    prompts={r.prompt() for r in hold}
    train=pairs(random.Random(2),"train",10,prompts)
    assert len({p.prompt() for p in hold+train})==len(hold+train)
    for a,b in zip(hold[::2],hold[1::2]):
        assert sorted(a.prompt())==sorted(b.prompt())
        assert a.answer()!=b.answer()
        assert noncopy(a) and noncopy(b)
