import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from experiments.raw_event_binding.run import (
    HELD,
    TRAIN,
    EventMemory,
    batch,
    episode,
)


def test_novel_pairs_and_counterfactual():
    assert set(HELD).isdisjoint(TRAIN)
    rng = np.random.default_rng(2)
    for fmt in range(3):
        a,b=episode(rng,HELD,7,fmt,True)
        assert len(a[0]) == len(b[0]) and a[1]!=b[1]
        assert a[0]!=b[0]


@pytest.mark.parametrize("pooled", [False,True])
def test_causal_pooling(pooled):
    torch.manual_seed(1)
    model=EventMemory(pooled).eval()
    x,m,y=batch([(b"ab=12;ab?",b"12\n")])
    prefix=model(x[:,:6],m[:,:6])
    full=model(x,m)
    torch.testing.assert_close(prefix,full[:,:6],atol=1e-6,rtol=1e-5)
    assert y[0,8].item()==ord("1")
