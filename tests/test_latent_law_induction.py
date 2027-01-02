import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from experiments.latent_law_induction.run import K, LawBank, N, generate


def test_persistent_law_preserves_repeated_swap_identity():
    model = LawBank()
    identity = torch.arange(N).repeat(K,1)
    identity[K//2:,0], identity[K//2:,1] = 1, 0
    with torch.no_grad():
        model.logits.fill_(-20)
        model.logits.scatter_(-1, identity[...,None], 20)
    ex = torch.tensor([[[2,2],[3,3],[4,4],[5,5]]])
    x = torch.tensor([0])
    fixed = model(ex,x,2,True,hard=True)
    mixed = model(ex,x,2,False,hard=True)
    assert torch.allclose(fixed[0,:2], torch.tensor([1.,0.]), atol=1e-6)
    assert torch.allclose(mixed[0,:2], torch.tensor([.5,.5]), atol=1e-6)


def test_holdout_support_keys_and_query_disjoint():
    for train in (True,False):
        ex,start,_ = generate(np.random.default_rng(117),32,4,"held",train=train)
        assert (((1 << ex[:,:,0]).sum(-1)%5 != 0) == train).all()
        assert not (start[:,:,None] == ex[:,None,:,0]).any()
