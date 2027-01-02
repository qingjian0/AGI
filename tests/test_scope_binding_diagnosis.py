import pytest

pytest.importorskip("torch")

from experiments.scope_binding_diagnosis.run import literal, pairs_for


def test_snap_uses_only_same_contiguous_literal():
    p=b"left=123\nright=987"
    assert literal(p,6,6,False)==b"2"
    assert literal(p,6,6,True)==b"123"
    assert literal(p,6,16,True) is None
    assert literal(p,17,6,True) is None
    assert literal(p,-1,0,True) is None


def test_independent_operand_oracles_are_explicit():
    p=b"a=12\nb=34"
    d=pairs_for(p,(2,3,7,8),(90,34))
    assert d["raw"]==(b"12",b"34")
    assert d["oracle_left"]==(b"90",b"34")
    assert d["oracle_right"]==(b"12",b"34")
    assert not d["left_correct"] and d["right_correct"]
