import pytest

torch = pytest.importorskip("torch")

from agi_ai.adaptive_cognition_training import CopySequence


@pytest.mark.parametrize("recompute", [False, True])
def test_exact_blocked_pointer_gradient(recompute):
    torch.manual_seed(90)
    a, b = CopySequence(8).double(), CopySequence(8).double()
    b.load_state_dict(a.state_dict())
    ids = torch.randint(0, 256, (3, 19))
    mask = torch.rand(3, 19) > .3
    mask[1] = False
    ids[~mask] = -1
    out = a(ids, mask)
    other = b(ids, mask, pointer_block_size=5, recompute_pointer=recompute)
    torch.testing.assert_close(out, other, atol=1e-10, rtol=1e-10)
    out.square().mean().backward()
    other.square().mean().backward()
    for x, y in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=1e-10, rtol=1e-10)


def test_blocked_pointer_rejects_invalid_size():
    model = CopySequence(8)
    ids = torch.ones(1, 4, dtype=torch.long)
    with pytest.raises(ValueError):
        model(ids, pointer_block_size=0)
    with pytest.raises(ValueError):
        model(ids, recompute_pointer=True)
