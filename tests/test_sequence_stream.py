import pytest

torch = pytest.importorskip("torch")

from agi_ai.unified_sequence import UnifiedSequence


@pytest.mark.parametrize("memory", [False, True])
def test_stream_parity(memory):
    torch.manual_seed(42)
    model = UnifiedSequence(width=8, memory=memory, block_size=5).double()
    x = torch.randint(0, 256, (3, 26))
    mask = torch.rand(x.shape) > .18
    mask[0, 8:17] = False
    mask[2] = False
    x[~mask] = 999
    expected = model(x, mask)
    a, s = model.advance(x[:, :8], mask=mask[:, :8])
    b, t = model.advance(x[:, 8:17], s, mask[:, 8:17])
    c, t = model.advance(x[:, 17:], t, mask[:, 17:])
    actual = torch.cat((a, b, c), dim=1)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    assert t.recurrent[:, 2].count_nonzero() == 0
    # The entire loss, not only forward predictions, must preserve gradients.
    params = tuple(model.parameters())
    ref = torch.autograd.grad(expected.square().sum(), params)
    got = torch.autograd.grad(actual.square().sum(), params)
    for lhs, rhs in zip(ref, got, strict=True):
        torch.testing.assert_close(lhs, rhs, rtol=1e-9, atol=1e-9)
    assert not t.detach().recurrent.requires_grad


@pytest.mark.parametrize("memory", [False, True])
def test_stream_reset_and_invalid_state(memory):
    model = UnifiedSequence(width=8, memory=memory)
    x = torch.randint(0, 256, (2, 5))
    logits, s = model.advance(x)
    torch.testing.assert_close(logits, model(x))
    with pytest.raises(ValueError):
        model.advance(x[:1], s)
    empty, t = model.advance(x, s, torch.zeros_like(x, dtype=torch.bool))
    assert not empty.any()
    torch.testing.assert_close(t.recurrent, s.recurrent)
    torch.testing.assert_close(t.context, s.context)
    _, again = model.advance(x)
    torch.testing.assert_close(again.recurrent, s.recurrent)
