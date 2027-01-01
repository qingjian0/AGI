import pytest

torch = pytest.importorskip("torch")
from agi_ai.unified_sequence import DeltaSequence, UnifiedSequence


@pytest.mark.parametrize("memory", [False, True])
def test_unified_sequence_causal_mask_and_reload(memory):
    torch.manual_seed(77)
    model = UnifiedSequence(16, memory, block_size=4)
    x = torch.randint(0, 256, (3, 11))
    changed = x.clone()
    changed[:, 7:] = torch.randint(0, 256, (3, 4))
    a = model(x)
    b = model(changed)
    assert a.shape == (3, 11, 256)
    torch.testing.assert_close(a[:, :7], b[:, :7])
    mask = torch.tensor([[True, False, True, True, False, True, True, True, False, False, True],
                         [False] * 11, [True] * 11])
    pad = torch.where(mask, x, -300)
    y = model(pad, mask)
    expected = model(x[0, mask[0]][None])
    torch.testing.assert_close(y[0, mask[0]], expected[0], atol=1e-5, rtol=1e-5)
    assert y[~mask].count_nonzero() == 0
    y[mask].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    copy = UnifiedSequence(16, memory, block_size=4)
    copy.load_state_dict(model.state_dict())
    torch.testing.assert_close(y, copy(pad, mask), rtol=0, atol=0)


def test_delta_all_positions_match_serial():
    torch.manual_seed(23)
    model = DeltaSequence(8, block_size=3).double()
    x = torch.randn(2, 7, 8, dtype=torch.float64, requires_grad=True)
    mask = torch.rand(2, 7) > .3
    q, k, v = model.qkv(x).chunk(3, -1)
    q, k, v = torch.nn.functional.normalize(q, dim=-1), torch.nn.functional.normalize(k, dim=-1), v.tanh()
    b = model.rate(x).sigmoid() * mask[..., None]
    s = torch.zeros(2, 8, 8, dtype=x.dtype)
    outputs = []
    for i in range(7):
        ki, qi = k[:, i:i + 1], q[:, i:i + 1]
        residual = b[:, i:i + 1] * (v[:, i:i + 1] - ki.bmm(s))
        s = s + ki.transpose(1, 2).bmm(residual)
        outputs.append(qi.bmm(s))
    reads = torch.cat(outputs, 1)
    g = model.gate(x).sigmoid()
    target = model.output(g * reads + (1 - g) * model.transform(x).tanh())
    actual = model(x, mask)
    torch.testing.assert_close(actual, target, rtol=1e-12, atol=1e-12)
    params = (x, *model.parameters())
    a = torch.autograd.grad(actual.square().sum(), params)
    b = torch.autograd.grad(target.square().sum(), params)
    for grad_actual, grad_reference in zip(a, b, strict=True):
        torch.testing.assert_close(grad_actual, grad_reference, rtol=1e-10, atol=1e-12)
