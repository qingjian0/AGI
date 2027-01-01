import pytest

torch = pytest.importorskip("torch")


def test_lexical_identity_not_first_character():
    from agi_ai.role_generalization import lexical

    x, full, _ = lexical(b"aaaa=2;aaab=3;out=aaaa")
    y, first, _ = lexical(b"aaaa=2;aaab=3;out=aaaa", first_only=True)
    assert torch.equal(x,y)
    assert full[0,4] == 0 and first[0,4] == 1
    assert full[0,10] == 1


def test_renamed_tokenization_and_gradient():
    from agi_ai.role_generalization import LexicalBinding, lexical

    a, ax, _ = lexical(b"aa=2;ab=3;out=aa")
    b, bx, _ = lexical(b"zzzz=2;zzzx=3;out=zzzz")
    assert torch.equal(a,b)
    assert torch.equal(ax,bx)
    model = LexicalBinding()
    z, scores = model(a[None],ax[None],return_roles=True)
    assert scores.shape == (1,9,40)
    z.sum().backward()
    assert torch.isfinite(model.roles.weight.grad).all()
