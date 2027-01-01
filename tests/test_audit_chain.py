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


def test_directed_budget():
    from experiments.audit_chain.adaptive import directed

    calls = []

    def audit(key):
        calls.append(key)
        return [1, 2, 2][key]

    answer, used = directed([1, 0, 2], [1, 1, 1], 0, audit, 2)
    assert used == 2
    assert calls == [0, 1]
    assert answer == (2, 2)
