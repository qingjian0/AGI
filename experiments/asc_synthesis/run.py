"""Paired held-out evaluation. Run with PYTHONPATH=src:. from repo root."""
import json
from pathlib import Path
from random import Random

from agi_ai.asc_conditional import plan
from agi_ai.asc_history import fit
from agi_ai.asc_synthesis import DOMAIN, Program, grammar, learn
from experiments.asc_conditional.run import episode

ROOT = Path(__file__).parent
RULES = {
    "distance": lambda a, b, c: abs(a-b)+c,
    "upper": lambda a, b, c: max(a, b)+c,
    "lower": lambda a, b, c: min(a, b)+2,
    "outside": lambda a, b, c: (a*b+c)%11,
}
TRAIN = [i for i, (a, b, _) in enumerate(DOMAIN) if (a+b)%3]
TEST = [x for i, x in enumerate(DOMAIN) if i not in TRAIN]


def endpoint(probe, rule):
    # Independent oracle for chain() calibration probes only.
    writes = probe.writes
    old, new = writes[1][1][0], writes[0][1][0]
    limit = rule(old-48, new-48, not writes[-1][1].isdigit())
    return new if len(writes)-3 <= limit else old


def evaluate(model, rule):
    correct = sum(model.transition_radius(a+48, b+48, bool(c)) == rule(a, b, c)
                  for a, b, c in TEST)
    solved = cost = tasks = 0
    for a, b, flag in TEST:
        if flag:
            continue  # Each episode offers both write modes.
        for depth in range(1, 13):
            tasks += 1
            prefix, actions, goals = episode(tasks, depth, b+48)
            root = prefix[1][0]
            prefix = prefix[:1] + ((root, bytes([48+a])),) + prefix[2:]
            steps = plan(model, prefix, actions, goals)
            if steps is None:
                continue
            cost += len(steps)
            current = leaf = a
            for dst, arg in steps:
                if dst == root:
                    if depth <= rule(current, b, not arg.isdigit()):
                        leaf = b
                    current = b
                else:
                    leaf = b
            solved += current == leaf == b
    return dict(correct=correct, solved=solved, tasks=tasks, actions=cost)


def main():
    programs = grammar()
    results = dict(programs=len(programs), test=len(TEST), train=len(TRAIN))
    models = {}
    for name, rule in RULES.items():
        def answer(probe):
            return endpoint(probe, rule)

        expr, rows, count = learn(programs, TRAIN, answer, budget=3)
        random_counts = [learn(programs, TRAIN, answer, rng=Random(seed),
                               budget=3)[2] for seed in range(32)]
        record = results[name] = dict(probes=4*len(rows), remaining=count,
                                      random_unique=sum(n == 1 for n in random_counts))
        if expr is None:
            assert name == "outside" and count == 0
            continue
        models[name] = expr
        record["asc6"] = evaluate(fit(rows)[1], rule)
    path = ROOT / "models.json"
    path.write_text(json.dumps(models, indent=2)+"\n")
    for name, expr in json.loads(path.read_text()).items():
        stats = evaluate(Program(0, 0, expr), RULES[name])
        assert stats["correct"] == len(TEST) and stats["solved"] == stats["tasks"]
        results[name]["asc7"] = stats
    report = json.dumps(results, indent=2)
    (ROOT / "results.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
