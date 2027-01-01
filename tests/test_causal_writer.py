import pytest

torch = pytest.importorskip("torch")

from agi_ai.auto_writer import AutoWriter
from agi_ai.causal_writer import CausalWriter


@pytest.mark.parametrize("mode", ["soft", "hard"])
@pytest.mark.parametrize("additive", [False, True])
def test_prefix_chunk_and_mask_parity(mode, additive):
    torch.manual_seed(17)
    model = CausalWriter(8).double()
    model.gate_mode = mode
    pairs = torch.randint(256, (4, 13, 2))
    mask = torch.rand(4, 13) > .3
    full = model.encode_stream(pairs, additive, write_mask=mask)
    prefix = model.encode_stream(pairs[:, :6], additive, write_mask=mask[:, :6])
    tail = model.encode_stream(pairs[:, 6:], additive, carry=prefix, write_mask=mask[:, 6:])
    assert torch.equal(full.count, tail.count)
    assert torch.allclose(full.total, tail.total, atol=1e-14, rtol=1e-14)
    assert torch.allclose(full.memory, tail.memory, atol=1e-12, rtol=1e-12)
    bad = pairs.clone()
    bad[~mask] = -999
    assert torch.equal(model.encode(bad, additive, write_mask=mask), full.memory)
    empty = model.encode_stream(pairs[:, :0], additive, carry=full, write_mask=mask[:, :0])
    assert empty.memory is full.memory
    assert torch.equal(full.count[:, 0], mask.sum(1))


def test_chunked_gradients_and_parameter_match():
    torch.manual_seed(29)
    model = CausalWriter(8).double()
    other = AutoWriter(8)
    assert [(n, p.shape) for n, p in model.named_parameters()] == [
        (n, p.shape) for n, p in other.named_parameters()]
    x = torch.randint(256, (3, 9, 2))
    a = model.encode_stream(x)
    a.memory.square().sum().backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    p = model.encode_stream(x[:, :4])
    b = model.encode_stream(x[:, 4:], carry=p)
    b.memory.square().sum().backward()
    for n, v in model.named_parameters():
        if n in grads:
            assert torch.allclose(grads[n], v.grad, atol=1e-11, rtol=1e-11)
    assert "router.0.weight" in grads


def test_rejects_invalid_active_input_and_carry():
    model = CausalWriter(8)
    x = torch.randint(256, (2, 6, 2))
    with pytest.raises(IndexError):
        model.encode(torch.full_like(x, -1))
    carry = model.encode_stream(x)
    with pytest.raises(ValueError, match="incompatible"):
        model.encode_stream(x[:1], carry=carry)
