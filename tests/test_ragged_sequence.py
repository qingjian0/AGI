import pytest

torch = pytest.importorskip("torch")

from agi_ai.sequence_stream import SequenceState, _dense
from agi_ai.unified_sequence import UnifiedSequence


def row_reference(model, ids, old, mask):
    dim = 0 if model.memory else 1
    ys, hs, cs = [], [], []
    for i in range(ids.shape[0]):
        state = SequenceState(old.recurrent[:, i:i+1], old.context.narrow(dim, i, 1))
        out = model.embedding.weight.new_zeros(ids.shape[1], 256)
        if mask[i].any():
            z, state = _dense(model, ids[i, mask[i]][None], state)
            out[mask[i]] = z[0]
        ys.append(out)
        hs.append(state.recurrent)
        cs.append(state.context)
    return torch.stack(ys), SequenceState(torch.cat(hs, 1), torch.cat(cs, dim))


@pytest.mark.parametrize("memory", [True, False])
@pytest.mark.parametrize("lengths", [[7, 0, 4, 7, 1, 4, 7, 0], [7, 0, 3, 4, 1, 6, 13, 12]])
def test_ragged_group_outputs_and_input_gradients(memory, lengths):
    torch.manual_seed(120)
    model = UnifiedSequence(width=7, memory=memory, block_size=4).double()
    ids = torch.randint(0, 256, (8, 13))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for n, length in enumerate(lengths):
        mask[n, torch.randperm(13)[:length]] = True
    ids[~mask] = -42
    old = SequenceState(torch.randn(1, 8, 7, dtype=torch.float64, requires_grad=True),
                        torch.randn((8, 7, 7) if memory else (1, 8, 7),
                                    dtype=torch.float64, requires_grad=True))
    y, state = model.advance(ids, old, mask)
    ref, target = row_reference(model, ids, old, mask)
    for a, b in ((y, ref), (state.recurrent, target.recurrent), (state.context, target.context)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    assert torch.equal(state.recurrent[:, ~mask.any(1)], old.recurrent[:, ~mask.any(1)])
    params = [*model.parameters(), old.recurrent, old.context]

    def loss(out, s):
        return out.square().mean() + s.recurrent.square().mean() + s.context.square().mean()

    a = torch.autograd.grad(loss(y, state), params)
    b = torch.autograd.grad(loss(ref, target), params)
    for actual, expected in zip(a, b, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
