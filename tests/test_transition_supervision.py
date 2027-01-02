import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
from experiments.transition_supervision.run import (
    Inducer,
    baseline,
    generate,
    tensor,
)


def test_evidence_induction_and_nonbijective_held_trace():
    rng = np.random.default_rng(17)
    for family in ("seen", "held", "square"):
        ex, starts, chain, trace = generate(rng, 48, 8, family)
        assert np.all(starts[..., None] != ex[np.arange(48), chain[:, 0], None, :, 0])
        pred, valid = baseline(ex, starts, chain)
        assert valid.any()
        assert np.all(pred[valid] == trace[..., -1][valid])
        assert (trace[:, 0, -1] == trace[:, 1, -1]).any()


def test_local_transition_loss_backpropagates():
    ex, starts, chain, trace = generate(np.random.default_rng(19), 8, 3, "seen", True)
    model = Inducer()
    out, logits = model(tensor(ex), tensor(starts[:, 0]), tensor(chain))
    row = torch.arange(8)[:, None]
    local = logits[row, tensor(chain), tensor(trace[:, 0, :-1])]
    torch.nn.functional.cross_entropy(
        local.flatten(0, 1), tensor(trace[:, 0, 1:].flatten())
    ).backward()
    assert torch.isfinite(out).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
