import pytest

pytest.importorskip("torch")

from experiments.learned_query_stop.early import early_cases
from experiments.learned_query_stop.run import HALT, QUERY, build, feature, simulate


def test_expert_and_early_graph_agree_with_generated_reference():
    for cases in (build(19911,3,2),early_cases(19917,12,2)):
        for q,code,flags in cases:
            for answer,flag in zip(q.answers,flags,strict=True):
                pair,_=simulate(code,flag)
                assert str(pair[0]-pair[1]).encode()+b"\n"==answer


def test_no_first_reachable_query_prior():
    q,code,flags=build(19919,2,1)[0]
    from experiments.learned_query_stop.run import expert

    def first_query(x):
        op=x[:4].index(1.)
        return HALT if op==QUERY else expert(op,bool(x[5]),bool(x[7]))

    for flag in flags:
        pair,_=simulate(code,flag,first_query)
        target,_=simulate(code,flag)
        assert pair!=target
    assert q.answers[0]!=q.answers[1]


def test_stack_state_and_flag_are_distinct_features():
    assert feature(QUERY,False,True)!=feature(QUERY,True,False)
