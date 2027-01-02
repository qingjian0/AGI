import pytest

from agi_ai.affine_patch import AffinePatch, induce_affine_patch, majority


def test_exact_unknown_syndromes():
    constraints = (0b101011, 0b011100, 0b110011)
    anchor = 27
    seen = set()

    def member(x):
        seen.add(x)
        return all(((x ^ anchor) & s).bit_count() % 2 == 0 for s in constraints)

    law = induce_affine_patch(6, anchor, -9, member, rank_cap=3)
    assert law is not None
    assert len(seen) < 1 << 6
    assert all(law.predict(x) == (-9 if member(x) else 0) for x in range(1 << 6))
    early = induce_affine_patch(6, anchor, -9, member, rank_cap=3, check_all=False)
    assert early == law


def test_invalid_rank_and_ambiguity():
    assert induce_affine_patch(5, 0, 1, lambda x: x == 0, rank_cap=3) is None
    assert induce_affine_patch(5, 0, 1, lambda x: None, rank_cap=3) is None
    with pytest.raises(ValueError):
        AffinePatch(3, 0, (0, 0, 0), 2, 1)
    with pytest.raises(ValueError):
        induce_affine_patch(3, 0, 1, lambda x: True, rank_cap=True)


def test_majority_and_unknown_change():
    # Persistent measurement error and a true shift can give the very same
    # transcript; the membership learner cannot distinguish them.
    a = induce_affine_patch(4, 0, 2, lambda x: x%2 == 0, rank_cap=3)
    b = induce_affine_patch(4, 0, 2, lambda x: x%2 == 0, rank_cap=3)
    assert a == b and a.predict(8) == 2
    assert majority([0, 4, 0]) == 0
    assert majority([0, 4]) is None
    with pytest.raises(ValueError):
        majority([float('nan')])


def test_first_match_prior_can_hide_conflict():
    def member(x):
        return x in (0, 2, 3)

    assert induce_affine_patch(2, 0, 1, member, rank_cap=2) is None
    early = induce_affine_patch(2, 0, 1, member, rank_cap=2, check_all=False)
    assert early is not None and early.predict(3) == 0 and member(3)
