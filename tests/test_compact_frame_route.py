import random

import pytest

torch = pytest.importorskip("torch")

from agi_ai.compact_frame_route import DECLARE, LOCAL, POP, PUSH, READ, UP, CompactFrameRouter
from experiments.scope_structural_generalization.run import (
    FrameRouter,
    plan,
    tensor_batch,
    variants,
)


@pytest.mark.parametrize("declared", [False, True, "density"])
def test_matched_soft_hard_and_gradient(declared):
    rows = [r for i in range(3) for r in variants(*plan(random.Random(i),4,8))]
    ev, _, slots, n, f, _ = tensor_batch(rows,8,4)
    old = FrameRouter(declared).double()
    new = CompactFrameRouter(declared).double()
    new.load_state_dict(old.state_dict())
    for hard in (False,True):
        y = old(ev,slots,n,f,hard)
        z = new(ev,slots,n,f,hard)
        torch.testing.assert_close(y,z,rtol=1e-12,atol=1e-13)
        if not hard:
            scale = torch.randn_like(y)
            (y*scale).sum().backward()
            (z*scale).sum().backward()
            torch.testing.assert_close(old.score.grad,new.score.grad,rtol=1e-11,atol=1e-12)


def test_pop_reopen_read_and_future_zero():
    e = torch.tensor([[(DECLARE,0),(PUSH,0),(DECLARE,0),(READ,0),
                       (POP,0),(PUSH,0),(DECLARE,1),(UP,0),(READ,0),
                       (LOCAL,1),(POP,0),(READ,0)]])
    a,b = FrameRouter().double(),CompactFrameRouter().double()
    b.load_state_dict(a.state_dict())
    x,y = a(e,5,2,2),b(e,5,2,2)
    torch.testing.assert_close(x,y)
    assert not y[0,0,2:].any()
    assert not y[0,1,4:].any()
    assert y[0,2,1]==0 and y[0,2,2]==0 and y[0,2,4]==0
