import random

import pytest

torch = pytest.importorskip("torch")

from experiments.joint_real_context.run import pack_spans


def test_span_target_bytes_and_exposure_match():
    raw=torch.arange(128).reshape(1,-1)+2
    batches=[pack_spans(raw,m,random.Random(87)) for m in ("causal","shuffle","ordered")]
    assert all(x.shape==(1,129) for x,_,_ in batches)
    x,y,m=batches[0]
    for xx,yy,mm in batches:
        assert mm.sum()==12 and torch.equal(yy[mm],y[m])
        assert sorted(torch.cat([xx[0,:1],yy[0]]).tolist())==sorted(
            torch.cat([x[0,:1],y[0]]).tolist())
    ordered=batches[-1]
    start=int(ordered[-1][0].nonzero()[0])
    assert ordered[0][0,start]==1
    assert all(v not in ordered[0][0,:start+1] for v in ordered[1][ordered[-1]])
