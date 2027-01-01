from agi_ai.numeric_cognition import (
    Candidate,
    Evidence,
    Mapping,
    Observation,
    Query,
    disagreement_query,
    learn_candidates,
    select_mapping,
)


def fixture() -> tuple[Mapping, Mapping, tuple[Query, ...]]:
    alphabet = b"abcdefghij"
    a = Mapping(alphabet, (2, 7, 9, 1, 0, 5, 3, 8, 4, 6))
    b = Mapping(alphabet, (7, 2, 9, 1, 0, 5, 3, 8, 4, 6))
    q = tuple(Query(op, x, y, c) for op in "+-" for x in alphabet
              for y in alphabet for c in (0, 1))
    return a, b, q


def obs(mapping: Mapping, query: Query) -> Observation:
    return Observation(query, *mapping.predict(query))


def test_learn_unlabeled_coordinates() -> None:
    a, _, qs = fixture()
    fit = learn_candidates(a.symbols, tuple(obs(a, q) for q in qs[::2]), seed=1)
    assert len(fit) == 1
    assert fit[0].mapping == a


def test_unobserved_symbol_rejects() -> None:
    a, _, queries = fixture()
    omit = a.symbols[0]
    data = tuple(obs(a, q) for q in queries
                 if omit not in (q.left, q.right, a.predict(q)[0]))
    assert not learn_candidates(a.symbols, data, attempts=64)


def test_group_repetitions_are_not_independent() -> None:
    a, b, queries = fixture()
    cs = (Candidate(a, 1, 1), Candidate(b, 1, 1))
    q = disagreement_query(cs, queries)
    assert q is not None
    assert a.predict(q) != b.predict(q)
    common = tuple(Evidence("same", obs(b, q)) for _ in range(100))
    assert select_mapping(cs, common).mapping is None
    fresh = tuple(Evidence(str(k), obs(a, q)) for k in range(3))
    assert select_mapping(cs, fresh).mapping == a
    assert select_mapping(cs, fresh + common).mapping == a


def test_predict_raw_bytes_with_borrow_and_carry() -> None:
    a, _, _ = fixture()
    inv = bytes(a.symbols[a.values.index(i)] for i in range(10))
    left = bytes([inv[9]] * 64)
    one = bytes([inv[0]] * 63 + [inv[1]])
    assert a.execute("+", left, one) == (bytes([inv[0]] * 64), 1)
    assert a.execute("-", bytes([inv[0]] * 64), one) == (left, 1)


def test_ties_and_out_of_family_evidence_abstain() -> None:
    a, b, queries = fixture()
    cs = (Candidate(a, 2, 4), Candidate(b, 2, 4))
    q = disagreement_query(cs, queries)
    assert q is not None
    third = next(s for s in a.symbols if s not in (a.predict(q)[0], b.predict(q)[0]))
    impossible = Evidence("out", Observation(q, third, 0))
    assert select_mapping(cs, (impossible,)).independent_groups == 0
    tie = tuple(Evidence(str(i), obs(a if i % 2 else b, q)) for i in range(4))
    assert select_mapping(cs, tie).mapping is None


def test_duplicate_records_not_extra_support() -> None:
    a, _, qs = fixture()
    data = tuple(obs(a, q) for q in qs)
    fit = learn_candidates(a.symbols, data * 3, attempts=30)
    assert fit[0].observations == len(data)
    assert fit[0].support == len(data)


def test_stricter_margin_abstains_on_weak_majority() -> None:
    a, b, queries = fixture()
    cs = (Candidate(a, 1, 1), Candidate(b, 1, 1))
    q = disagreement_query(cs, queries)
    assert q is not None
    data = tuple(Evidence(str(i), obs(a if i < 3 else b, q)) for i in range(5))
    assert select_mapping(cs, data).mapping == a
    assert select_mapping(cs, data, min_margin=3).mapping is None


def test_mixed_regimes_candidates_not_preprovided() -> None:
    a, b, queries = fixture()
    # Fixed mixture, inputs in both regimes. Joint truth is inaccessible to the learner.
    data = tuple(obs(a if i % 2 else b, q) for i, q in enumerate(queries))
    found = learn_candidates(a.symbols, data, attempts=256, seed=47, residual_search=True)
    assert {a, b} <= {item.mapping for item in found}


def test_agreement_probe_and_unmatched_rejection() -> None:
    from agi_ai.numeric_cognition import agreement_probe

    a, b, qs = fixture()
    cs = (Candidate(a, 1, 1), Candidate(b, 1, 1))
    discriminating = disagreement_query(cs, qs)
    challenge = agreement_probe(cs, qs)
    assert discriminating is not None and challenge is not None
    assert a.predict(challenge) == b.predict(challenge)
    impossible_symbol = next(s for s in a.symbols if s != a.predict(challenge)[0])
    majority = tuple(Evidence(str(i), obs(a, discriminating)) for i in range(3))
    impossible = Evidence("fresh4", Observation(challenge, impossible_symbol, 0))
    assert select_mapping(cs, majority + (impossible,)).mapping == a
    assert select_mapping(cs, majority + (impossible,), reject_unmatched=True).mapping is None
