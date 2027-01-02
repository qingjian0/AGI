"""Exact ragged prefix copying with grouped recurrent and pointer operations."""
import pytest

torch = pytest.importorskip("torch")

from agi_ai.adaptive_cognition_training import CopySequence
from agi_ai.copy_stream import CopyState
from agi_ai.sequence_stream import SequenceState


@pytest.mark.parametrize("lengths", [[7, 0, 3, 7, 3], [0, 0, 0, 0, 0]])
def test_grouped_history_state_and_gradient(lengths):
    torch.manual_seed(417)
    model = CopySequence(7).double()
    ids = torch.randint(0, 256, (5, 8))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for n, length in enumerate(lengths):
        mask[n, torch.randperm(8)[:length]] = True
    ids[~mask] = -25
    keys = tuple(torch.randn(n, 7, dtype=torch.float64, requires_grad=True)
                 for n in (5, 13, 5, 0, 8))
    tokens = tuple(torch.randint(0, 256, (len(k),)) for k in keys)
    old = CopyState(
        SequenceState(torch.randn(1, 5, 7, dtype=torch.float64, requires_grad=True),
                      torch.randn(5, 7, 7, dtype=torch.float64, requires_grad=True)),
        keys, tokens)
    ref, rs = model.advance(ids, old, mask)
    val, vs = model.advance(ids, old, mask, grouped=True)
    for a, b in ((val, ref), (vs.base.recurrent, rs.base.recurrent),
                 (vs.base.context, rs.base.context), *zip(vs.keys, rs.keys, strict=True)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    for a, b in zip(vs.ids, rs.ids, strict=True):
        assert torch.equal(a, b)
    inputs = [*model.parameters(), old.base.recurrent, old.base.context, *keys]

    def loss(y, state):
        return (y.square().mean() + state.base.recurrent.square().mean()
                + state.base.context.square().mean()
                + sum(k.square().sum() for k in state.keys))

    grads = torch.autograd.grad(loss(val, vs), inputs, allow_unused=True)
    expected = torch.autograd.grad(loss(ref, rs), inputs, allow_unused=True)
    for a, b in zip(grads, expected, strict=True):
        if a is None or b is None:
            assert a is None and b is None
        else:
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_grouped_chunks_full_prefix_and_gradient():
    torch.manual_seed(9)
    model = CopySequence(9).double()
    ids = torch.randint(0, 256, (5, 17))
    mask = torch.rand(5, 17) > .3
    ids[~mask] = -1
    reference = model(ids, mask)
    state = None
    output = []
    for a, b in [(0, 5), (5, 6), (6, 17)]:
        y, state = model.advance(ids[:, a:b], state, mask[:, a:b], grouped=True)
        output.append(y)
    actual = torch.cat(output, 1)
    torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
    ga = torch.autograd.grad(actual[mask].square().mean(), model.parameters())
    gb = torch.autograd.grad(reference[mask].square().mean(), model.parameters())
    for a, b in zip(ga, gb, strict=True):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_grouped_rejects_invalid_history_and_observations():
    model = CopySequence(5)
    ids = torch.tensor([[2], [5]])
    _, state = model.advance(ids, grouped=True)
    malformed = CopyState(state.base, state.keys, (torch.tensor([-1]), state.ids[1]))
    with pytest.raises(ValueError, match="history"):
        model.advance(ids, malformed, grouped=True)
    with pytest.raises(ValueError, match="observed byte"):
        model.advance(torch.tensor([[2], [-5]]), state, grouped=True)
    with pytest.raises(ValueError, match="mask"):
        model.advance(ids, state, torch.ones_like(ids), grouped=True)
