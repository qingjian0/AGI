import pytest

torch = pytest.importorskip("torch")

from agi_ai.adaptive_cognition_training import CopySequence
from agi_ai.causal_session import consume, generate


def test_copy_chunk_mask_and_gradient_parity():
    torch.manual_seed(192)
    full = CopySequence(8).double()
    chunked = CopySequence(8).double()
    chunked.load_state_dict(full.state_dict())
    ids = torch.randint(0, 256, (3, 11))
    mask = torch.rand(3, 11) > .35
    mask[1, :4] = False
    ids[~mask] = -1
    expected = full(ids, mask)
    actual = []
    state = None
    for a, b in [(0, 4), (4, 6), (6, 11)]:
        out, state = chunked.advance(ids[:, a:b], state, mask[:, a:b])
        actual.append(out)
    actual = torch.cat(actual, 1)
    torch.testing.assert_close(expected, actual, atol=1e-10, rtol=1e-10)
    expected[mask].square().mean().backward()
    actual[mask].square().mean().backward()
    for a, b in zip(full.parameters(), chunked.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-10)
    assert [len(t) for t in state.ids] == mask.sum(1).tolist()


def test_copy_free_generation_and_fork():
    torch.manual_seed(17)
    model = CopySequence(8).eval()
    prompts = [b'copy this', b'a different input']
    parent = consume(model, prompts, chunk_size=3)
    outputs, end = generate(model, parent, max_bytes=5)
    for i, prompt in enumerate(prompts):
        expected = bytearray()
        for _ in range(5):
            with torch.no_grad():
                token = int(model(torch.tensor([list(prompt+expected)]))[0, -1].argmax())
            expected.append(token)
            if token == 10:
                break
        assert outputs[i] == bytes(expected)
        assert len(parent.state.ids[i]) == len(prompt)
        assert end.state.ids[i].tolist() == list(prompt + expected)
    again, _ = generate(model, parent, max_bytes=5)
    assert outputs == again


def test_invalid_byte_and_ignored_empty_row():
    model = CopySequence(8)
    ids = torch.tensor([[2, 3], [0, -5]])
    mask = torch.tensor([[True, True], [False, False]])
    out, state = model.advance(ids, mask=mask)
    assert not out[1].any()
    assert len(state.ids[1]) == 0
    with pytest.raises(ValueError):
        model.advance(ids)
