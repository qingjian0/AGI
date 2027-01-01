"""Reproduce the ASC-5 failure and compare feature sets on matched observations."""
import json
from dataclasses import asdict
from pathlib import Path

from agi_ai.asc_conditional import learn
from agi_ai.asc_history import History, collect, fit, recall
from experiments.asc_conditional.run import episode, evaluate, oracle
from experiments.asc_growth.run import held

ROOT = Path(__file__).parent
WORLD = {"base": (3, 7), "digit": (3, 7, 57), "history": "context"}


def panel(seeds):
    tasks = [held(seed*10000+i, d, bool(i % 2)) for seed in seeds
             for d in (2, 5, 12, 24, 48, 96) for i in range(16)]
    plans = [episode(seed*10000+100*d+t, d, t) for seed in seeds
             for d in (1, 3, 5, 7, 9, 12) for t in range(48, 58)]
    return tasks, plans


def main():
    model, trace = learn(lambda p: oracle(p, "context"))
    report = {"asc5": evaluate(model, "context", *panel((101, 103, 107))),
              "asc5_calls": len(trace)}
    saved = {}
    for name, setting in WORLD.items():
        calls = []
        def observe(p):
            answer = oracle(p, setting)
            calls.append(answer)
            return answer

        rows = collect(observe)
        report[name] = {"calls": len(calls)}
        for label in ("no_history", "select"):
            errors, candidate = fit(rows, allow_history=label == "select")
            report[name][label] = {"conflicts": errors}
            saved[name + "/" + label] = asdict(candidate)
    path = ROOT / "models.json"
    path.write_text(json.dumps(saved, indent=2) + "\n")
    bank = {key: History(**v) for key, v in json.loads(path.read_text()).items()}
    fresh = panel((211, 223, 227))
    for name, setting in WORLD.items():
        for label in ("no_history", "select"):
            report[name][label]["held"] = evaluate(bank[name + "/" + label], setting, *fresh)
    report["replay_original"] = evaluate(bank["history/select"], "context", *panel((101, 103, 107)))
    # Check the same updated model, without switching back to another saved model.
    tasks, plans = fresh
    unchanged = [p for p in tasks if oracle(p, "context") == oracle(p, (3, 7))]
    unaffected = [e for e in plans if next(iter(e[2].values())) != 57]
    report["unchanged"] = evaluate(bank["history/select"], (3, 7), unchanged, unaffected)
    report["old_environment"] = evaluate(bank["history/select"], (3, 7), *fresh)
    report["switch"] = []
    candidates = [bank[k + "/select"] for k in WORLD]
    for name in ("base", "digit", "history", "base", "history", "digit"):
        setting = WORLD[name]
        selected, queries = recall(candidates, lambda p: oracle(p, setting))
        report["switch"].append(dict(environment=name, probes=queries,
                                     scores=evaluate(selected, setting, *fresh)))
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print([(r["environment"], len(r["probes"]), r["scores"]["correct"], r["scores"]["reached"]) for r in report["switch"]])


if __name__ == "__main__":
    main()
