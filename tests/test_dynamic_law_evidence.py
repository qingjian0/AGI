import pytest

from agi_ai.dynamic_law_evidence import LawEvidence


def test_history_cannot_certify_and_real_shift_witness():
    e = LawEvidence(7, {0: 1})
    assert e.trace(0, 1) == (None, 0)
    e.observe(0, 2)
    assert e.shift_witness
    assert e.trace(0, 2) == (None, 2)
    e.observe(2, 2)
    assert e.trace(0, 100) == (2, None)


def test_conflict_invalidates_even_complete_path():
    e = LawEvidence(7)
    e.observe(0, 0)
    assert e.trace(0, 10) == (0, None)
    e.observe(0, 1)
    assert e.conflict
    assert e.trace(0, 10) == (None, None)


def test_affine_rejection_not_shift_and_input_validation():
    e = LawEvidence(7)
    for x in range(3):
        e.observe(x, x*x)
    assert not e.shift_witness
    assert not e.affine_candidates()
    with pytest.raises(ValueError):
        e.observe(True, 1)
    with pytest.raises(ValueError):
        e.trace(0, -1)


def test_certificate_agrees_with_every_consistent_completion():
    from itertools import product

    e = LawEvidence(3, {1: 0})
    e.observe(0, 2)
    e.observe(2, 0)
    for start in range(3):
        for depth in range(6):
            pred, _ = e.trace(start, depth)
            if pred is None:
                continue
            for law in product(range(3), repeat=3):
                if any(law[x] != y for x, y in e.current.items()):
                    continue
                x = start
                for _ in range(depth):
                    x = law[x]
                assert x == pred


def test_read_only_evidence_prevents_accidental_certification():
    history = {0: 1}
    e=LawEvidence(3, history)
    history[0]=2
    assert e.history[0]==1
    with pytest.raises(TypeError):
        e.current[0]=2
    with pytest.raises(AttributeError):
        e.conflict=False
    assert e.trace(0, 1)==(None,0)


def test_long_observed_cycles_exact():
    e=LawEvidence(5)
    e.observe(0,1)
    e.observe(1,2)
    e.observe(2,3)
    e.observe(3,1)
    assert e.trace(0,10**12)==(1,None)
    assert e.trace(0,10**12+1)==(2,None)
    assert e.trace(0,2)==(2,None)
    assert e.trace(4,10**12)==(None,4)
