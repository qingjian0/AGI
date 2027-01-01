"""Raw-byte inference and offline role annotation checks."""

import pytest

torch = pytest.importorskip("torch")


def test_raw_binding_role_labels():
    from experiments.paired_semantics.run import SEEN, UNSEEN, panel
    from experiments.raw_binding.run import role_labels

    for names, templates in ((SEEN, (0, 1)), (UNSEEN, (2,))):
        x, y, texts = panel(33, 12, names, templates)
        targets = torch.tensor([role_labels(t) for t in texts])
        chars = x.gather(1, targets)
        assert chars.shape == (24, 9)
        assert set(chars[:, 6].tolist()) <= {ord("<"), ord(">")}
        assert set(chars[:, [1, 3]].flatten().tolist()) <= set(range(48, 58))
        assert y.reshape(-1, 2).sum(-1).eq(1).all()


def test_raw_binding_forward_and_gradient():
    from agi_ai.raw_binding import RawBinding

    m = RawBinding()
    x = torch.randint(0, 128, (4, 96))
    x[:, -8:] = 128
    z, s = m(x, return_roles=True)
    assert z.shape == (4,) and s.shape == (4, 9, 96)
    assert s.argmax(-1).lt(88).all()
    assert torch.equal(z, m(x))
    z.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
