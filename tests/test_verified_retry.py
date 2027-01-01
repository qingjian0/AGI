import pytest

torch = pytest.importorskip("torch")

from agi_ai.verified_retry import retry_prompt, targets


def test_retry_prompt_no_answer_and_supervision():
    p=b"Question: 1+2 -> "
    bad=b"9\n"
    known=retry_prompt(p,bad,False)
    unknown=retry_prompt(p,bad,None)
    assert b"incorrect" in known and b"unchecked" in unknown and b"3\n" not in known
    x,y,v,t=targets([known,unknown],[b"3\n",b"3\n"])
    assert (t.sum(1)==2).all()
    assert (v.sum(1)==torch.tensor([len(known)+1,len(unknown)+1])).all()
    for i in range(2):
        assert bytes(y[i,t[i]].tolist())==b"3\n"
        assert bytes(x[i,t[i]].tolist())==b" 3"
