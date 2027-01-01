from collections import Counter

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from experiments.continual_free_generation.run import (
    HELD,
    TRAIN,
    batch_rows,
    case_rows,
    interpolate_proposal,
)


def test_empirical_proposal_largest_admissible_step():
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    before, after = [p.detach().clone()], [torch.tensor([5., 6.])]
    fraction, checks = interpolate_proposal([p], before, after,
                                               lambda: bool(p.max() <= 3.))
    assert fraction == .25 and checks == 3
    assert torch.equal(p.detach(), torch.tensor([2., 3.]))


def test_all_rejected_restore():
    p = torch.nn.Parameter(torch.tensor([.12, .73]))
    before, after = [p.detach().clone()], [torch.tensor([1., 1.])]
    fraction, checks = interpolate_proposal([p], before, after, lambda: False)
    assert (fraction, checks) == (0., 4)
    assert torch.equal(p.detach(), before[0])


def test_actual_pair_labels_and_masks():
    rows = case_rows(HELD, 41, 16, longer=True)
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a[0] == b[0] and Counter(a[2]) == Counter(b[2])
        assert a[3] != b[3]
        for name,x,_,answer in (a,b):
            assert answer == (repr(HELD[name](x))+"\n").encode()
    inp, labels, observed, target = batch_rows(rows)
    for i,(_,_,p,a) in enumerate(rows):
        assert bytes(inp[i, :len(p)].tolist()) == p
        assert bytes(labels[i,target[i]].tolist()) == a
        assert observed[i,target[i]].all()
    assert set(TRAIN).isdisjoint(HELD)
