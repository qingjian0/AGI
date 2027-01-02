import pytest

torch = pytest.importorskip("torch")


def test_event_state_ignores_padding_and_differentiates():
    from experiments.event_state.run import EvidenceState

    torch.manual_seed(17)
    model = EvidenceState(width=5).double()
    x = torch.randn(2, 7, 2, dtype=torch.float64)
    valid = torch.arange(7)[None] < torch.tensor([[5], [7]])
    y = model(x, valid)
    x = x.clone()
    x[0, 5:] = 100.
    torch.testing.assert_close(model(x, valid), y)
    torch.testing.assert_close(model(x[:1, :5], valid[:1, :5]), y[:1])
    y.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_evidence_uses_only_prompt_and_is_causal():
    from experiments.event_state.run import features
    from experiments.experience_structure.run import EventSequence

    torch.manual_seed(9)
    model = EventSequence(content=True).eval()
    v = features(model, [(b"abcdgh?", b"2/2\n", [4]),
                         (b"abcdgh?", b"8/8\n", []),
                         (b"abcdxy?", b"3/2\n", [4])])
    torch.testing.assert_close(v[0], v[1])
    torch.testing.assert_close(v[0][:4], v[2][:4])
