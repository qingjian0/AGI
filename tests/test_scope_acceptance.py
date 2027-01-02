from collections import Counter

import pytest

from agi_ai.causal_quad import score
from experiments.scope_acceptance.fixtures import (
    CAP,
    FAMILIES,
    _run_generated,
    build,
    route_heuristic,
)


@pytest.mark.parametrize("family",FAMILIES)
def test_scope_quad_is_exact_noncopy_and_deterministic(family):
    cases = build(9971,family,count=8)
    assert cases==build(9971,family,count=8)
    for case in cases:
        q = case.quad
        assert all(Counter(p)==Counter(q.prompts[0]) for p in q.prompts)
        assert q.answers[0]==q.answers[2] and q.answers[1]==q.answers[3]
        assert q.answers[0]!=q.answers[1]
        assert score(q,q.answers,max_bytes=CAP)["strict"]
        for p,a,operands in zip(q.prompts,q.answers,case.operands,strict=True):
            assert set(a)&(set(b"0123456789")-set(p))
            assert tuple(route_heuristic(p,"called_decl"))==operands
            assert (str(operands[0]-operands[1])+"\n").encode()==a
        # Scope-blind first/last textual assignments cannot change between
        # relevant-only variant and original.
        for mode in ("latest_name","outer_first"):
            assert route_heuristic(q.prompts[0],mode)==route_heuristic(q.prompts[1],mode)


def test_generator_rejects_arbitrary_text_before_compile():
    names = tuple("abcdefghij")
    with pytest.raises(ValueError):
        _run_generated("siblings",names[:-1]+("x(): print(1)",),tuple(range(1,9)),
                       False,False,False,False)
