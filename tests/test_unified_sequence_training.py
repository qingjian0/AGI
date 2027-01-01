"""The shared trainer must not leak teacher-forced answers into greedy decode."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")
from experiments.unified_sequence.run import greedy, score


class Echo(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.one_hot(x, 256).float()*10


def test_greedy_does_not_feed_truth():
    # Given prompt A, truth B,B. Teacher forcing would recover the second B
    # but free-running Echo keeps emitting A, so the whole answer is wrong.
    x = torch.tensor([[65,66,0],[67,67,0]])
    y = torch.tensor([[66,66,0],[67,67,0]])
    mask = torch.tensor([[True,True,False],[True,True,False]])
    assert greedy(Echo(),x,y,mask)==(1,2)
    _, logits = score(Echo(),(x,y,mask))
    assert int(((logits.argmax(-1)==y)&mask).sum())==3


def test_greedy_rejects_noncontiguous_answers():
    x=torch.ones(1,3,dtype=torch.long)
    with pytest.raises(AssertionError):
        greedy(Echo(),x,x,torch.tensor([[True,False,True]]))
