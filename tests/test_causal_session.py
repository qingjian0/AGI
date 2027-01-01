import pytest

torch = pytest.importorskip("torch")

from agi_ai.causal_session import consume, generate
from agi_ai.unified_sequence import UnifiedSequence


@pytest.mark.parametrize("memory", [False, True])
def test_session_exact_ragged_reuse(memory):
    torch.manual_seed(5)
    model = UnifiedSequence(width=8, memory=memory).double()
    prompts = [b"one", b"several bytes", b"x"]
    initial = consume(model, prompts, chunk_size=4)
    grown = consume(model, [b"!abc", b"", b"foo"], initial, chunk_size=2)
    for i, text in enumerate([b"one!abc", b"several bytes", b"xfoo"]):
        logits = model(torch.tensor([list(text)]))
        torch.testing.assert_close(grown.next_logits[i], logits[0,-1], atol=1e-10, rtol=1e-10)
    again = consume(model, prompts, chunk_size=4)
    # Reusing a shared prefix cannot have mutated the first state.
    torch.testing.assert_close(initial.next_logits, again.next_logits)
    torch.testing.assert_close(initial.state.recurrent, again.state.recurrent)
    torch.testing.assert_close(initial.state.context, again.state.context)
    # Forced terminal byte covers stop behavior and state including the stop.
    with torch.no_grad():
        model.decoder.weight.zero_()
        model.decoder.bias.zero_()
        model.decoder.bias[10] = 1
        start = consume(model, prompts)
        generated, end = generate(model, start, max_bytes=12)
        assert generated == [b"\n"] * len(prompts)
        direct = consume(model, [p+b"\n" for p in prompts])
        torch.testing.assert_close(end.state.recurrent,direct.state.recurrent)
        torch.testing.assert_close(end.state.context,direct.state.context)


def test_session_validates_bounds_and_batch():
    model = UnifiedSequence(width=8)
    with pytest.raises(ValueError):
        consume(model,[b""])
    s=consume(model,[b"x"])
    with pytest.raises(ValueError):
        consume(model,[b"x", b"y"],s)
    with pytest.raises(ValueError):
        generate(model,s,max_bytes=0)
