from experiments.audit_chain.run import pattern, predict, solve


def test_invariant():
    a = (2,) * 6 + (8,) * 3
    b = (1,) * 6 + (9,) * 3
    assert pattern(a) == pattern(b)
    assert predict(a, {pattern(a): 0.1})[0] == 2
    assert predict(b, {pattern(b): 0.9})[0] == 9


def test_budget():
    calls = []

    def audit(key):
        calls.append(key)
        return 1

    assert solve([0, 1], 0, [0, 1], audit, 1) == (1, 1)
    assert calls == [0]
