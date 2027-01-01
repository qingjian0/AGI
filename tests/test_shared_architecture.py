import pytest

torch = pytest.importorskip("torch")
from agi_ai.shared_architecture import SharedRelationalSequence
from agi_ai.unified_sequence import UnifiedSequence


def test_relational_causal_prefix_and_mask():
    torch.manual_seed(11)
    model = SharedRelationalSequence(width=16).double()
    x = torch.tensor([[5, 10, 15, 20, 25], [3, 2, 1, 0, 255]])
    full = model(x)
    torch.testing.assert_close(full[:, :3], model(x[:, :3]))
    mask = torch.tensor([[True, False, True, False, True], [False]*5])
    altered = x.clone()
    altered[~mask] = -999
    masked = model(altered, mask)
    compact = model(x[:1, [0, 2, 4]])
    torch.testing.assert_close(masked[0, mask[0]], compact[0])
    assert torch.count_nonzero(masked[~mask]) == 0


def test_relational_all_parameters_have_finite_gradient_and_budget():
    torch.manual_seed(71)
    model = SharedRelationalSequence(width=32)
    gru = UnifiedSequence(width=32, memory=False)
    p = sum(x.numel() for x in model.parameters())
    q = sum(x.numel() for x in gru.parameters())
    assert abs(p-q) / q < .01
    x = torch.randint(256, (3, 16))
    output = model(x)
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())
    with pytest.raises(ValueError):
        SharedRelationalSequence(width=32, heads=3)


def test_relational_matches_explicit_pair_binding():
    from agi_ai.shared_architecture import RelationalContext

    torch.manual_seed(99)
    op = RelationalContext(8, heads=2).double()
    x = torch.randn(2, 7, 8, dtype=torch.float64, requires_grad=True)
    valid = torch.ones(2, 7, dtype=torch.bool)
    actual = op(x, valid)
    q, k, v = (p.reshape(2, 7, 2, 4) for p in op.qkv(x).chunk(3, -1))
    explicit = []
    for i in range(7):
        logits = (q[:, i:i+1] * k[:, :i+1]).sum(-1) / 2
        explicit.append((logits.softmax(1)[..., None] * v[:, :i+1]).sum(1))
    r = torch.stack(explicit, 1).reshape(2, 7, 8)
    gate = op.gate(x).sigmoid()
    expected = gate * op.output(r) + (1-gate) * op.local(x).tanh()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    params = [x, *op.parameters()]
    a = torch.autograd.grad(actual.square().sum(), params)
    b = torch.autograd.grad(expected.square().sum(), params)
    for ai, bi in zip(a, b, strict=True):
        torch.testing.assert_close(ai, bi, atol=1e-12, rtol=1e-12)


def test_relational_stream_is_explicitly_unsupported():
    model = SharedRelationalSequence(width=8)
    with pytest.raises(NotImplementedError):
        model.advance(torch.zeros((1, 4), dtype=torch.long))
