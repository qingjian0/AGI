"""Run from repo root with PYTHONPATH=src:. python experiments/asc_abstraction/run.py"""
import json
from pathlib import Path

from agi_ai.asc_abstraction import compress, cost, freeze, unpack
from agi_ai.asc_extension import Extended, learn, run
from agi_ai.asc_synthesis import DOMAIN
from experiments.asc_synthesis.run import TRAIN, TEST, endpoint, evaluate

ROOT = Path(__file__).parent


def gap(a, b, c):
    return abs((a*b+c)%11-a)


def floor(a, b, c):
    return max((a*b+c)%11, 3)


def trial(rule, library):
    expr, trace, rows = learn(TRAIN, lambda p: endpoint(p, rule), library)
    assert set(rows) <= set(TRAIN)
    return expr, dict(probes=4*len(rows), scanned=sum(s[1] for s in trace),
                      accepted=expr is not None)


def main():
    previous = json.loads((ROOT.parent / "asc_extension/results.json").read_text())
    tasks = {k: freeze(previous[k]["full"]["expr"]) for k in ("gap", "floor", "offset")}
    rules = dict(gap=gap, floor=floor, offset=lambda a,b,c: (a*b+c)%11+2)
    report = {}
    seed, _ = compress(tasks, 2)
    assert len(seed["defs"]) == 1
    report["seed"] = seed
    for name, rule in {
        "gap_plus": lambda a,b,c: gap(a,b,c)+1,
        "gap_min": lambda a,b,c: min(gap(a,b,c), b),
        "floor_plus": lambda a,b,c: floor(a,b,c)+1,
    }.items():
        expr, report[name] = trial(rule, list(tasks.values()))
        assert expr is not None
        tasks[name], rules[name] = expr, rule

    books = {}
    for cap in (0, 1, 2, 3):
        book, removed = compress(tasks, cap)
        library, restored = unpack(json.loads(json.dumps(book)))
        assert restored == tasks
        assert all(run(expr, *x) == rules[k](*x) for k, expr in restored.items() for x in DOMAIN)
        books[cap] = book
        report[str(cap)] = dict(tokens=cost(book), removed=removed,
                                replay=len(restored)*len(DOMAIN))
    path = ROOT / "memory.json"
    path.write_text(json.dumps(books[3], indent=2)+"\n")
    memory, restored = unpack(json.loads(path.read_text()))
    assert "@0" in memory and books[3]["defs"]["@1"][1] == "@0"
    for name, rule in {
        "source_child": lambda a,b,c: min((a*b+c)%11,a),
        "gap_child": lambda a,b,c: max(gap(a,b,c),b),
        "floor_child": lambda a,b,c: abs(floor(a,b,c)-b),
    }.items():
        report[name] = {}
        for label, library in {
            "all_tasks": restored.values(),
            "one": unpack(books[1])[0].values(),
            "two": unpack(books[2])[0].values(),
            "three": memory.values(),
        }.items():
            expr, record = trial(rule, list(library))
            if expr is not None:
                stats = evaluate(Extended(0, 0, expr), rule)
                assert stats["correct"] == len(TEST) and stats["solved"] == stats["tasks"]
                record.update(stats)
            report[name][label] = record
    assert not report["source_child"]["all_tasks"]["accepted"]
    assert report["source_child"]["two"]["accepted"]
    assert report["gap_child"]["two"]["accepted"]
    assert not report["floor_child"]["two"]["accepted"]
    assert report["floor_child"]["three"]["accepted"]
    (ROOT / "results.json").write_text(json.dumps(report, indent=2)+"\n")
    for k in range(4):
        print(k, report[str(k)]["tokens"])
    for k in ("source_child", "gap_child", "floor_child"):
        print(k, report[k])


if __name__ == "__main__":
    main()
