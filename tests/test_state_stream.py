"""Chunk carry and padding are actual state contracts, not ability claims."""
import copy

import pytest

torch = pytest.importorskip("torch")
from agi_ai.state import RelationState


@pytest.mark.parametrize("additive", [False, True])
def test_chunk_forward_and_gradients(additive):
    torch.manual_seed(75)
    full = RelationState(8, 12).double()
    split = copy.deepcopy(full)
    pairs = torch.randint(12, (3, 65, 2))
    q = torch.randint(12, (3,))
    base = torch.randn(3, 8, 8, dtype=torch.double)
    a = base.clone().requires_grad_()
    b = base.clone().requires_grad_()
    state_a = full.encode(pairs, additive, initial_state=a)
    state_b = b
    for chunk in pairs.split(11, dim=1):
        state_b = split.encode(chunk, additive, initial_state=state_b)
    torch.testing.assert_close(state_a, state_b, rtol=1e-12, atol=1e-12)
    full.lookup(state_a, q, 2).square().mean().backward()
    split.lookup(state_b, q, 2).square().mean().backward()
    torch.testing.assert_close(a.grad, b.grad, rtol=1e-10, atol=1e-12)
    for p, r in zip(full.parameters(), split.parameters(), strict=True):
        torch.testing.assert_close(p.grad, r.grad, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(a.detach(), base)
    torch.testing.assert_close(b.detach(), base)


def test_masked_ragged_padding_and_empty_chunks():
    torch.manual_seed(76)
    model = RelationState(8, 12).double()
    pairs = torch.randint(12, (3, 9, 2))
    mask = torch.rand(3, 9) > 0.5
    mask[2] = False
    pairs[~mask] = -999
    base = torch.randn(3, 8, 8, dtype=torch.double)
    state = model.encode(pairs, initial_state=base, write_mask=mask)
    for i in range(3):
        expected = model.encode(pairs[i:i+1, mask[i]], initial_state=base[i:i+1])
        torch.testing.assert_close(state[i:i+1], expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(model.encode(pairs[:, :0], initial_state=base), base)


def test_reset_counterexample_and_invalid_ids():
    m = RelationState(12, 12)
    with torch.no_grad():
        m.embedding.weight.copy_(torch.eye(12))
        m.score[-1].bias.fill_(30)
        first = torch.tensor([[[1, 8]]])
        last = torch.tensor([[[2, 9]]])
        query = torch.tensor([1])
        carry = m.encode(first)
        assert m.lookup(m.encode(last), query, 1).argmax().item() != 8
        assert m.lookup(m.encode(last, initial_state=carry), query, 1).argmax().item() == 8
        with pytest.raises(IndexError):
            m.encode(torch.tensor([[[-1, 3]]]))
        with pytest.raises(IndexError):
            m.lookup(carry, torch.tensor([-1]), 1)
        with pytest.raises(ValueError):
            m.encode(last, initial_state=torch.zeros(2, 12, 12))
        with pytest.raises(ValueError):
            m.encode(last, write_mask=torch.ones(1, 1))
