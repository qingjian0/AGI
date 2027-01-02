import pytest

torch = pytest.importorskip('torch')

from agi_ai.causal_computation import DecimalTransducer, digit_tensor, operands
from experiments.causal_computation.run import labels


def test_binding_respects_overwrites_and_operand_order():
    prompt=b'left=1\nright=20\nleft = 45\nleft\t- right => '
    assert operands(prompt)==(b'45',b'20')
    assert operands(prompt.replace(b'left\t- right',b'right-left'))==(b'20',b'45')
    for invalid in (b'x=1\nx-y => ',b'x=1\nx+x => ',b'if=1\nif-if => ',
                    b'x=01\nx-x => ',b'__debug__=1\n__debug__-__debug__ => ',b'x=1\nx-x => 2',b'x=1\nx-x => \n'):
        with pytest.raises(ValueError):
            operands(invalid)


def test_forward_gradient_shape_and_equal_parameter_budget():
    pairs=[(b'12',b'38'),(b'7',b'7')]
    x=digit_tensor(pairs)
    y,s=labels(pairs,2)
    models=[DecimalTransducer(r,terminal_anchor=True) for r in (True,False)]
    assert all(sum(v.numel() for v in m.parameters())==4004 for m in models)
    for model in models:
        p,sign=model(x)
        assert p.shape==(4,2,10) and sign.shape==(4,2)
        assert torch.allclose(p.sum(-1),torch.ones(4,2))
        assert torch.allclose(sign.sum(-1),torch.ones(4))
        loss=model.objective(x,y,s)
        loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())


def test_generation_depends_only_on_each_prompt_and_cap():
    model=DecimalTransducer()
    a=b'x=8\ny=5\nx-y => '
    b=b'x=8734562\ny=4567326\nx-y => '
    assert model.generate([a,b])[0]==model.generate([a])[0]
    assert model.generate([a,b],limit=1)==[v[:1] for v in model.generate([a,b])]
    assert model.generate([b'x=1\nx+x => '])==[b'']
