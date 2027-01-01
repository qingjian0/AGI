"""Integrated full Core forward/backward and optimizer-step parity."""
import pytest

torch = pytest.importorskip("torch")

from torch.nn import functional as F

from agi_ai.block_delta import BlockDeltaCore
from agi_ai.core import Core, graph, rules


def test_joint_core_block_delta_adam_parity():
    torch.manual_seed(31)
    a = Core(8).double()
    b = BlockDeltaCore(8, 7).double()
    b.load_state_dict(a.state_dict())
    x = torch.randint(256, (3, 34))
    edges, nodes, k = graph(3, 5)
    pairs, q, y = rules(3)
    for m in (a,b):
        z,h = m.edge(m.encode(edges), nodes[:,0], k)
        loss = (F.cross_entropy(m.language(x[:,:-1]), x[:,-1])
                + F.cross_entropy(z,nodes[:,1])
                + F.binary_cross_entropy_with_logits(h, torch.zeros_like(h))
                + F.cross_entropy(m.infer(pairs,q),y))
        loss.backward()
    for p1,p2 in zip(a.parameters(),b.parameters(),strict=True):
        if p1.grad is not None:
            assert torch.allclose(p1.grad,p2.grad,atol=1e-10,rtol=1e-10)
    for m in (a,b):
        torch.optim.Adam(m.parameters(),lr=.003).step()
    for p1,p2 in zip(a.parameters(),b.parameters(),strict=True):
        assert torch.allclose(p1,p2,atol=1e-10,rtol=1e-10)
