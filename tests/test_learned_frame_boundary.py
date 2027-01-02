import pytest

torch = pytest.importorskip('torch')

from experiments.learned_frame_boundary.run import Gate, canonical, encode


def test_prefix_survival_excludes_internal_spaces():
    prefix=Gate(True)
    bag=Gate(False)
    with torch.no_grad():
        prefix.logits.fill_(-10)
        prefix.logits[32]=10
        prefix.logits[9]=10
        bag.logits.copy_(prefix.logits)
    x=encode([b'  name = value', b'\tname = value'])
    assert prefix(x,hard=True).sum(-1).tolist()==[2,1]
    assert bag(x,hard=True).sum(-1).tolist()==[4,3]


def test_canonical_uses_predicted_counts_not_ground_truth():
    p=b'def f():\n\treturn x\n'
    gate=Gate(True)
    with torch.no_grad():
        gate.logits.fill_(-10)
        gate.logits[9]=10
    assert canonical(p,gate)==b'def f():\n    return x\n'
    with torch.no_grad():
        gate.logits[9]=-10
    assert canonical(p,gate)==p


def test_relative_stack_handles_different_sibling_indentation():
    from experiments.learned_frame_boundary.relative_stack import transform_branch
    p=b'def root():\n    def x():\n        pass\n    def y():\n        pass\n    return x()\n'
    q=transform_branch(p)
    assert canonical(q,None,stack=True)==p
    assert canonical(q,None)!=p
