import pytest

torch = pytest.importorskip("torch")

from agi_ai.joint_retention import combine_gradients


def test_project_blocks_negative_shared_dot():
    old = (torch.tensor([2.,0.]), None, torch.tensor([3.]))
    new = (torch.tensor([-1.,1.]), torch.tensor([4.]), None)
    out, cosine = combine_gradients(old,new,"project")
    assert cosine < 0
    assert torch.equal(out[0],torch.tensor([2.,1.]))
    assert torch.equal(out[1],new[1])
    assert torch.equal(out[2],old[2])


def test_balance_and_sum():
    old=(torch.tensor([2.,0.]),)
    new=(torch.tensor([0.,8.]),)
    assert torch.equal(combine_gradients(old,new,"sum")[0][0],torch.tensor([2.,8.]))
    assert torch.equal(combine_gradients(old,new,"balanced")[0][0],torch.tensor([2.,2.]))
    with pytest.raises(ValueError):
        combine_gradients(old,new,"unknown")
