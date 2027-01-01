"""Run with PYTHONPATH=src:. python experiments/asc_extension/run.py"""
import json
from pathlib import Path

from agi_ai.asc_extension import Extended, learn
from experiments.asc_synthesis.run import RULES, TRAIN, TEST, endpoint, evaluate

ROOT = Path(__file__).parent


def trial(rule, library=(), exhaustive=False):
    expr, trace, rows = learn(TRAIN, lambda p: endpoint(p, rule), library, exhaustive=exhaustive)
    assert set(rows) <= set(TRAIN)
    record = dict(probes=4*len(rows), stages=trace, expr=expr)
    if expr is not None:
        stats = evaluate(Extended(0, 0, json.loads(json.dumps(expr))), rule)
        record.update(stats)
        assert stats["correct"] == len(TEST) and stats["solved"] == stats["tasks"]
    return record


def main():
    results = {"source": trial(RULES["outside"])}
    source = results["source"]
    assert source["expr"] and source["stages"][-1][0] == "expand"
    path = ROOT / "library.json"
    path.write_text(json.dumps([source["expr"]], indent=2)+"\n")
    library = json.loads(path.read_text())
    for name, rule in {
        "gap": lambda a, b, c: abs((a*b+c)%11-a),
        "floor": lambda a, b, c: max((a*b+c)%11, 3),
        "offset": lambda a, b, c: (a*b+c)%11+2,
    }.items():
        cold, warm = trial(rule), trial(rule, library)
        assert cold["expr"] is None and warm["expr"] is not None
        assert warm["stages"][-1][0] == "reuse"
        full = trial(rule, exhaustive=True)
        assert full["expr"] and full["stages"][-1][0] == "compose"
        results[name] = dict(cold=cold, warm=warm, full=full)
    results["negative"] = trial(lambda a, b, c: (a*a+b*b+c)%13, library)
    assert results["negative"]["expr"] is None
    for name in ("distance", "upper", "lower"):
        results[name] = trial(RULES[name], library)
        assert results[name]["expr"] and len(results[name]["stages"]) == 1
    report = json.dumps(results, indent=2)
    (ROOT / "results.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
