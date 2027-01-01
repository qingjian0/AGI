"""Exact affine block composition incl. padding and parameter gradients."""
import pytest

torch = pytest.importorskip("torch")

from agi_ai.block_delta import BlockDeltaCore
from agi_ai.tree_delta import TreeDeltaCore, tree_delta


@pytest.mark.parametrize("additive", [False, True])
def test_tree_vs_block_with_masks_and_carry(additive):
    torch.manual_seed(37)
    a, b = BlockDeltaCore(9, 7).double(), TreeDeltaCore(9, 7, 5).double()
    b.load_state_dict(a.state_dict())
    pairs = torch.randint(256,(2,113,2))
    mask = torch.rand(2,113) > .15
    pairs[~mask] = -999
    carry = torch.randn(2,9,9,dtype=torch.double)
    ca, cb = carry.clone().requires_grad_(), carry.clone().requires_grad_()
    sa = a.encode(pairs,additive,initial_state=ca,write_mask=mask)
    sb = b.encode(pairs,additive,initial_state=cb,write_mask=mask)
    assert torch.allclose(sa,sb,atol=1e-11,rtol=1e-11)
    sa.square().sum().backward()
    sb.square().sum().backward()
    assert torch.allclose(ca.grad,cb.grad,atol=1e-10,rtol=1e-10)
    for x,y in zip(a.parameters(),b.parameters(),strict=True):
        if x.grad is not None:
            assert torch.allclose(x.grad,y.grad,atol=1e-10,rtol=1e-10)


def test_tree_rejects_and_empty():
    k = torch.zeros(2,0,3)
    v = torch.zeros(2,0,4)
    r = torch.zeros(2,0,1)
    s = torch.rand(2,3,4)
    assert tree_delta(k,v,r,s) is s
    with pytest.raises(ValueError):
        tree_delta(k,v,r,s,group_blocks=0)
