import pytest

pytest.importorskip("torch")

from experiments.learned_call_event.run import complete_labels, transform
from experiments.scope_acceptance.fixtures import build
from experiments.scope_factorized_memory.run import batch


def test_only_offline_tail_call_label_changes():
    source=b'def outer():\n    return callee()\nresult = outer()\n'
    _,_,y,words=batch([source],True)
    base=y.clone()
    assert complete_labels([source],words,y.clone(),False).equal(base)
    adjusted=complete_labels([source],words,y.clone(),True)
    change=(adjusted!=base).nonzero().tolist()
    assert len(change)==1
    _,j=change[0]
    assert words[0][j].group()==b'callee'
    assert int(adjusted[0,j])==3
    assert not (base==3).any()


def test_format_and_nesting_preserve_reference():
    c=build(8111,'shadow',1)[0]
    for mode in ('space','nested'):
        q,pairs=transform(c,mode)
        assert pairs==c.operands
        assert q.answers==c.quad.answers
        assert q.prompts!=c.quad.prompts
