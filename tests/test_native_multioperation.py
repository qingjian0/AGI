import pytest

torch = pytest.importorskip("torch")

from agi_ai.causal_computation import digit_tensor
from agi_ai.native_multioperation import SharedDecimalCell, parse


def test_parser_overwrites_and_rejects():
    assert parse(b'a=4\nb=5\na=2\na+b => ') == ((b'2', b'5'), 0)
    assert parse(b'a=4\nb=5\na-b => ') == ((b'4', b'5'), 1)
    for s in (b'a=4\na*c => ', b'a=03\na+a => ', b'a=1\na+b => ', b'if=1\nif+if => '):
        with pytest.raises(ValueError):
            parse(s)


def test_probability_normalization_grad_and_equal_budget():
    digits = digit_tensor([(b'27', b'36'), (b'99', b'83')])
    m = SharedDecimalCell(anchored=True)
    control = SharedDecimalCell(recurrent=False)
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in control.parameters())
    outputs = m(digits, torch.tensor([0, 1]))
    assert outputs[0].shape == (4, 2, 10)
    for x in outputs:
        assert torch.allclose(x.sum(-1), torch.ones_like(x.sum(-1)), atol=1e-6)
    o = m.objective(digits, torch.tensor([0, 1]), torch.zeros(4, 2, dtype=torch.long),
                    torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    o.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_generated_output_cap_and_batch_independence():
    m = SharedDecimalCell(anchored=True)
    a, b = b'a=2\nb=3\na+b => ', b'a=236\nb=77\na-b => '
    assert m.generate([a, b])[0] == m.generate([a])[0]
    assert m.generate([a], limit=1)[0] == m.generate([a])[0][:1]
    assert m.generate([b'x=0\nx/y => ']) == [b'']
