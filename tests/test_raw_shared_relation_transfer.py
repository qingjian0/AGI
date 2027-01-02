"""Tests for empirical raw relation transfer, including label-preserving stress."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from experiments.raw_shared_relation_transfer.adversary import near_collision
from experiments.raw_shared_relation_transfer.run import RawRelation, encode, exact, renamed


def test_real_relation_control_preserves_labels():
    rows=[('a',('b','a','z','a'),1),('alpha',('alpha','beta','alpha','q'),0)]
    for p in [renamed(rows,42),near_collision(rows,42,32)]:
        assert exact(p)==2
        assert [r[2] for r in p]==[1,0]
        assert len({p[0][0],*p[0][1]})==3


def test_raw_relation_gradient_and_shape():
    rows=[('a',('b','a','z','a'),1),('alpha',('alpha','beta','alpha','q'),0)]
    x,y=encode(rows)
    m=RawRelation()
    out=m(x)
    assert out.shape==(2,4)
    loss=torch.nn.functional.cross_entropy(out,y)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
