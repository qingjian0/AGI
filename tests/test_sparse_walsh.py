import pytest

np = pytest.importorskip("numpy")
from agi_ai.sparse_walsh import (
    SparseLaw,
    audit_frozen,
    discover,
    signs,
    walsh_transform,
)


def test_walsh_transform_matches_definition():
    values = np.arange(8) - 3
    assert np.allclose(walsh_transform(values), signs(range(8), range(8)).T @ values)


def test_unknown_high_order_support_discovered_and_matched_budget():
    true = SparseLaw(8, ((255, 3.), (0, -2.)))
    for method in ("hash", "hash_peel", "hash_exact_peel", "random_omp"):
        calls = []
        def read(x, calls=calls):
            calls.append(x)
            return true.predict(x)
        candidate, ledger, _ = discover(8, read, budget=216, max_terms=2,
                                         seed=5, method=method)
        assert len(calls) == len(set(calls)) == len(ledger) == 216
        assert all(abs(candidate.predict(x)-true.predict(x)) < 1e-7 for x in range(256))
        accepted = audit_frozen(candidate, ledger, read, samples=30, seed=19)
        assert accepted.accepted and accepted.error_fraction_upper < .1
        assert len(calls) == len(set(calls)) == 246


def test_off_support_mutation_not_certified():
    law = SparseLaw(5, ((31, 2.),))
    ledger = {0: 2.}
    # One changed point may be missed by a small audit, but exhaustive held
    # audit must reject. A future change is outside the audit's guarantee.
    result = audit_frozen(law, ledger, lambda x: law.predict(x)+(x == 7),
                          samples=31, seed=3)
    assert not result.accepted and result.mismatches == 1


def test_invalid_arguments_and_bad_oracle():
    with pytest.raises(ValueError):
        discover(4, lambda _: 0, budget=17, max_terms=3, seed=4)
    with pytest.raises(ValueError):
        discover(4, lambda _: float("nan"), budget=9, max_terms=1, seed=4,
                 bucket_bits=2)
    with pytest.raises(ValueError):
        audit_frozen(SparseLaw(2, ()), {0: 0., 1: 0.}, lambda _: 0.,
                     samples=3, seed=1)


def test_indistinguishable_discovery_and_audit_transcript():
    truth = SparseLaw(8, ((255, 2.),))
    observed = []
    def read(x):
        observed.append(x)
        return truth.predict(x)
    candidate, ledger, _ = discover(8, read, method="hash_peel", budget=144,
                                     max_terms=2, seed=10)
    original = audit_frozen(candidate, ledger, read, samples=32, seed=20)
    assert original.accepted
    hidden = next(x for x in range(256) if x not in observed)
    changed = []
    def rival(x):
        changed.append(x)
        return truth.predict(x)+(x == hidden)
    other, rival_ledger, _ = discover(8, rival, method="hash_peel", budget=144,
                                      max_terms=2, seed=10)
    second = audit_frozen(other, rival_ledger, rival, samples=32, seed=20)
    assert changed == observed and original == second
    assert other == candidate and ledger == rival_ledger
    assert abs(other.predict(hidden)-rival(hidden)) > .9
    with pytest.raises(ValueError):
        SparseLaw(8, [(1, 2.)])


def test_robust_refit_corrects_coefficient_with_no_new_observations():
    from agi_ai.sparse_walsh import robust_refit
    truth = SparseLaw(6, ((13, 2.), (41, -3.)))
    ledger = {x: truth.predict(x)+(6 if x < 6 else 0) for x in range(64)}
    proposal = SparseLaw(6, ((13, 1.8), (41, -2.7)))
    fitted = robust_refit(proposal, ledger)
    assert all(abs(fitted.predict(x)-truth.predict(x)) < 1e-7 for x in range(64))
    assert proposal.terms == ((13, 1.8), (41, -2.7))
