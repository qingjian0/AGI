import pytest

from agi_ai.causal_quad import Quad, score


def fixture():
    return Quad((b"abcd",b"bacd",b"abdc",b"badc"),(b"x\n",b"y\n",b"x\n",b"y\n"))


def test_constant_output_does_not_pass():
    q=fixture()
    assert score(q,q.answers)["strict"]
    s=score(q,(b"x\n",)*4)
    assert s["nuisance_output_unchanged"]==2 and s["causal_pair_correct"]==0
    assert not s["strict"]


def test_reject_counterfactual_or_protocol_mismatch():
    q=fixture()
    with pytest.raises(ValueError):
        Quad(q.prompts,(b"x\n",)*4)
    with pytest.raises(ValueError):
        Quad((b"abcx",*q.prompts[1:]),q.answers)
    with pytest.raises(ValueError):
        score(q,q.answers,max_bytes=1)
    with pytest.raises(ValueError):
        score(q,(b"x\nz",*q.answers[1:]))


def test_impossible_target_cap_rejected_even_for_short_predictions():
    q=fixture()
    with pytest.raises(ValueError):
        score(q,(b"",)*4,max_bytes=1)
