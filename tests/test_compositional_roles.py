import pytest

torch = pytest.importorskip("torch")


def test_factored_roles_gradients():
    from agi_ai.compositional_roles import CompositionalRoles
    from agi_ai.role_generalization import lexical
    model = CompositionalRoles()
    ids, eq, _ = lexical(b"a=1\nb=2\nif a<b:\n r=a\nelse:\n r=b\nout=r%2")
    z, roles = model(ids[None], eq[None], return_roles=True)
    assert z.shape == (1,)
    assert roles.shape == (1, 9, 40)
    z.sum().backward()
    assert torch.isfinite(model.roles.weight.grad).all()


def test_held_variants_are_balanced():
    from experiments.compositional_roles.run import panel
    from experiments.role_generalization.run import TEST
    ids, _, roles, y, texts = panel(7, 5, TEST, (3, 4))
    assert ids.shape == (10, 40)
    assert roles.shape == (10, 9)
    assert y.reshape(-1, 2).sum(1).eq(1).all()
    assert all("(" in text for text in texts)
