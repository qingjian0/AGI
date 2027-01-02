"""Restricted lexical event and factorized readout contract."""
import pytest

torch = pytest.importorskip("torch")

from experiments.scope_acceptance.fixtures import FAMILIES, build
from experiments.scope_factorized_memory.run import FactorizedNet, batch, choose, harder


def test_factor_readout_with_oracle_roles_is_only_restricted_law():
    for family in FAMILIES:
        case=build(7007,family,1)[0]
        for prompt,pair in zip(case.quad.prompts,case.operands,strict=True):
            _,_,roles,words=batch([prompt],True)
            w=words[0]
            identity={v.group():i for i,v in enumerate(w)}
            key=torch.eye(len(w))[[identity[v.group()] for v in w]]
            pred=choose(roles[0,:len(w)].tolist(),key,w,"factorized")
            assert tuple(map(int,pred))==pair


def test_batch_and_gradient():
    case=build(7009,"siblings",1)[0]
    x,mask,y,_=batch(case.quad.prompts,True)
    net=FactorizedNet()
    logits,key=net(x,mask)
    assert logits.shape[:2]==x.shape[:2]
    assert key.shape[-1]==32
    assert torch.isfinite(logits).all() and torch.isfinite(key).all()
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.parameters())


def test_pass_stress_keeps_counterfactual_outputs():
    case=build(7013,"deep",1)[0]
    q,pairs=harder(case)
    assert q.answers==case.quad.answers and pairs==case.operands
    assert all(b"pass" in x for x in q.prompts)
