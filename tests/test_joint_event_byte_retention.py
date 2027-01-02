import pytest

torch=pytest.importorskip("torch")

from experiments.joint_event_byte_retention.run import EventSequence, lexical


def test_lexical_event_spans_are_offline_labels():
    source=b'x = 12\n# note\n'
    labels=lexical(source)
    assert len(labels)==len(source)
    assert labels[0]==2
    assert labels[4]==4 and labels[5]==5
    assert labels[7]==10 and labels[8]==11


def test_zero_event_readout_initial_and_causal():
    torch.manual_seed(12)
    model=EventSequence()
    x=torch.tensor([[10,12,43,54],[1,2,3,4]])
    with torch.no_grad():
        assert torch.equal(model(x),model.base(x))
        model.decode_event.weight.fill_(.3)
        out,p=model(x,auxiliary=True)
        changed=x.clone()
        changed[:,2:]=99
        z,q=model(changed,auxiliary=True)
        assert torch.allclose(out[:,:2],z[:,:2],atol=1e-6,rtol=0)
        assert torch.allclose(p[:,:2],q[:,:2],atol=1e-6,rtol=0)
