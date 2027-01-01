import pytest

torch = pytest.importorskip("torch")

from agi_ai.block_delta import BlockDeltaCore, block_delta
from agi_ai.core import Core


@pytest.mark.parametrize("block_size", [1, 7, 32])
@pytest.mark.parametrize("additive", [False, True])
def test_block_state_grad_and_chunks(block_size, additive):
    torch.manual_seed(99)
    ref = Core(12).double()
    fast = BlockDeltaCore(12, block_size).double()
    fast.load_state_dict(ref.state_dict())
    x = torch.randint(256, (3, 51, 2))
    mask = torch.rand(3, 51) > .25
    x[~mask] = -333
    carry = torch.randn(3, 12, 12, dtype=torch.float64) * .1
    a = carry.clone().requires_grad_()
    b = carry.clone().requires_grad_()
    y = ref.encode(x, additive, initial_state=a, write_mask=mask)
    z = fast.encode(x, additive, initial_state=b, write_mask=mask)
    assert torch.allclose(y, z, rtol=1e-12, atol=1e-12)
    y.square().sum().backward()
    z.square().sum().backward()
    assert torch.allclose(a.grad, b.grad, rtol=1e-10, atol=1e-11)
    for p, q in zip(ref.parameters(), fast.parameters(), strict=True):
        if p.grad is not None:
            assert torch.allclose(p.grad, q.grad, rtol=1e-10, atol=1e-11)
    pre = fast.encode(x[:, :19], additive, initial_state=carry, write_mask=mask[:, :19])
    post = fast.encode(x[:, 19:], additive, initial_state=pre, write_mask=mask[:, 19:])
    assert torch.allclose(post, z, rtol=1e-12, atol=1e-12)


def test_empty_and_invalid_inputs():
    k = torch.zeros(2, 0, 3)
    v = torch.zeros(2, 0, 4)
    rates = torch.zeros(2, 0, 1)
    state = torch.randn(2, 3, 4)
    assert block_delta(k, v, rates, state) is state
    with pytest.raises(ValueError):
        block_delta(k, v, rates, state, block_size=0)
    with pytest.raises(ValueError):
        block_delta(k, v, rates, state[:, :, :3])
    with pytest.raises(IndexError):
        BlockDeltaCore(8).encode(torch.full((2, 3, 2), -1, dtype=torch.long))


def test_repeated_key_saturation_and_mask():
    # All writes crowd into one coordinate; rates alternate overwrite and
    # almost no update. This stresses the triangular solve with repeated keys.
    length = 513
    k = torch.ones(1, length, 1, dtype=torch.float64)
    torch.manual_seed(7)
    v = torch.randn(1, length, 3, dtype=torch.float64)
    rates = torch.ones(1, length, 1, dtype=torch.float64)
    rates[:, ::3] = 1e-9
    rates[:, 1::3] = 0
    carry = torch.randn(1, 1, 3, dtype=torch.float64)
    expected = carry
    for i in range(length):
        expected = expected + rates[:, i:i + 1] * (v[:, i:i + 1] - expected)
    actual = block_delta(k, v, rates, carry, block_size=128)
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)
