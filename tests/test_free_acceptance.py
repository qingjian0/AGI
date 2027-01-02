import pytest

from agi_ai.free_acceptance import FreeCase, compare, evaluate, summarize


def cases():
    return [FreeCase("f", "p", b"abc", b"x\n"),
            FreeCase("f", "p", b"acb", b"y\n")]


def test_only_prompt_and_fixed_budget_received():
    def predict(prompts, *, max_bytes, stop_byte):
        assert prompts == [b"abc", b"acb"]
        assert (max_bytes, stop_byte) == (4, 10)
        return [b"x\n", b"y\n"]
    rows = evaluate(cases(), predict, max_bytes=4)
    assert summarize(rows)["strict_pairs"] == 1
    assert summarize(rows)["noncopy_exact"] == 2


def test_no_overrun_or_after_stop():
    for outputs in ([b"abcdef", b"y\n"], [b"x\na", b"y\n"], [b"x\n"]):
        with pytest.raises(ValueError):
            evaluate(cases(), lambda *a, outputs=outputs, **kw: outputs, max_bytes=4)


def test_pair_comparison_requires_same_inputs():
    a = evaluate(cases(), lambda *a, **kw: [b"x\n", b"y\n"])
    b = evaluate(cases(), lambda *a, **kw: [b"x\n", b"z\n"])
    assert compare(b, a)["gains"] == 1
    assert compare(a, b)["losses"] == 1
    b[0]["prompt_sha256"] = "different"
    with pytest.raises(ValueError):
        compare(a,b)


def test_duplicate_prompt_and_pair_rejected():
    with pytest.raises(ValueError):
        evaluate([cases()[0], cases()[0]], lambda *a, **kw: [])
    with pytest.raises(ValueError):
        evaluate(cases()[:1], lambda *a, **kw: [])


def test_reject_stale_or_forged_derived_fields():
    reference = evaluate(cases(), lambda *a, **kw: [b"x\n", b"z\n"])
    for key, value in (("exact", True), ("terminated", False),
                       ("noncopy_tokens", -1), ("noncopy_aligned", 1),
                       ("noncopy", False), ("output", "790a61")):
        candidate = [dict(r) for r in reference]
        candidate[1][key] = value
        with pytest.raises(ValueError):
            summarize(candidate)
        with pytest.raises(ValueError):
            compare(reference, candidate)


def test_reject_empty_or_duplicate_evidence():
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        compare([], [])
    rows = evaluate(cases(), lambda *a, **kw: [b"x\n", b"y\n"])
    with pytest.raises(ValueError):
        summarize(rows + rows)


def test_validate_custom_terminator_and_unchanged_schema():
    custom = [FreeCase("f", "p", b"abc", b"x!"),
              FreeCase("f", "p", b"acb", b"y!")]
    rows = evaluate(iter(custom), lambda *a, **kw: [b"x!", b"y!"], stop_byte=33)
    assert summarize(rows)["exact"] == 2
    assert compare(rows, rows)["mcnemar_exact_p"] == 1.


def test_compare_rejects_inconsistent_noncopy_metadata_between_arms():
    reference = evaluate(cases(), lambda *a, **kw: [b"z\n", b"z\n"])
    candidate = [dict(r) for r in reference]
    candidate[0].update(noncopy=False, noncopy_tokens=0)
    # Internally feasible because the prompt itself is not in the evidence row.
    assert summarize(candidate)["noncopy_n"] == 1
    with pytest.raises(ValueError):
        compare(reference, candidate)


def test_compare_requires_equal_generation_cap():
    def predict(*a, **kw):
        return [b"x\n", b"y\n"]
    a = evaluate(cases(), predict, max_bytes=4)
    b = evaluate(cases(), predict, max_bytes=24)
    with pytest.raises(ValueError, match="protocol"):
        compare(a, b)
    b[0]["max_bytes"] = 1
    with pytest.raises(ValueError, match="protocol"):
        summarize(b)


def test_legacy_comparison_requires_explicit_opt_in():
    rows = evaluate(cases(), lambda *a, **kw: [b"x\n", b"y\n"])
    legacy = [{k: v for k, v in row.items() if k not in ("max_bytes", "stop_byte")}
              for row in rows]
    assert summarize(legacy)["exact"] == 2
    with pytest.raises(ValueError, match="protocol"):
        compare(legacy, legacy)
    assert compare(legacy, legacy, allow_legacy=True)["gains"] == 0
    with pytest.raises(ValueError, match="protocol"):
        compare(rows, legacy, allow_legacy=True)


def test_reject_mixed_protocol_and_stop_tampering():
    rows = evaluate(cases(), lambda *a, **kw: [b"x\n", b"y\n"])
    rows[1]["max_bytes"] = 25
    with pytest.raises(ValueError, match="protocol"):
        summarize(rows)
    rows[1]["max_bytes"] = rows[0]["max_bytes"]
    rows[1]["stop_byte"] = 33
    with pytest.raises(ValueError, match="protocol"):
        summarize(rows)
