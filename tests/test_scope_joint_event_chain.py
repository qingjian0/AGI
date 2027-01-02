import pytest

torch=pytest.importorskip("torch")

from experiments.learned_frame_boundary.run import Gate
from experiments.scope_joint_event_chain.unknown_guard import conservative_guard


def test_unknown_guard_preserves_observed_logits_and_abstains_others():
    gate=Gate(True)
    with torch.no_grad():
        gate.logits.fill_(1)
    before=gate.logits.detach().clone()
    unknown=conservative_guard(gate,{32,9,97})
    assert torch.equal(gate.logits[[32,9,97,256]],before[[32,9,97,256]])
    assert (gate.logits[unknown]<0).all()
    assert gate(torch.tensor([[32,65,97]]),hard=True).tolist()==[[1.,0.,0.]]
    with pytest.raises(ValueError):
        conservative_guard(gate,{256})
