"""CPU pilot, paired environments. Run from the repository root."""
import json
from dataclasses import asdict
from pathlib import Path
from random import Random

from agi_ai.asc_active import Probe
from agi_ai.asc_conditional import Conditional, learn, plan
from agi_ai.asc_growth import Propagation
from experiments.asc_growth.run import held, simulate

ROOT = Path(__file__).parent


def oracle(p, setting):
    if setting == "context":
        # Hidden exception only for 8 -> 9. Calibration uses 0 -> 9.
        values, links = {}, {}
        for dst, src in p.writes:
            if src.isdigit():
                links.pop(dst, None)
                value = src[0]
            else:
                links[dst] = src
                value = values[src]
            limit = 0 if (values.get(dst), value) == (56, 57) else (3 if src.isdigit() else 7)
            values[dst] = value
            for key in values:
                node = key
                for _ in range(limit):
                    if node not in links:
                        break
                    node = links[node]
                    if node == dst:
                        values[key] = value
                        break
        return values[p.query]
    return simulate(p, setting)


def episode(seed, depth, target):
    rng = Random(seed)
    names = [b"var" + bytes([97+i//26, 97+i%26]) for i in rng.sample(range(676), depth+2)]
    source, root, *rest = names
    old = bytes([48 + (target - 49) % 10])
    value = bytes([target])
    prefix = [(source, value), (root, old)]
    prefix.extend(zip(rest, [root] + rest[:-1]))
    actions = [(root, value), (root, source), (rest[-1], value)]
    rng.shuffle(actions)
    return tuple(prefix), tuple(actions), {root: target, rest[-1]: target}


def evaluate(model, setting, tasks, episodes):
    stats = dict(correct=0, wrong=0, reject=0, reached=0, failed=0, no_plan=0,
                 planned_steps=0, one_step=0)
    for p in tasks:
        answer = model.execute(p) if model else None
        stats["reject" if answer is None else
              "correct" if answer == oracle(p, setting) else "wrong"] += 1
    for prefix, actions, goals in episodes:
        steps = plan(model, prefix, actions, goals)
        if steps is None:
            stats["no_plan"] += 1
            continue
        stats["planned_steps"] += len(steps)
        stats["one_step"] += int(len(steps) == 1)
        ok = all(oracle(Probe(prefix + steps, k), setting) == v for k, v in goals.items())
        stats["reached" if ok else "failed"] += 1
    return stats


def direct(setting, episodes):
    reached = 0
    for prefix, actions, goals in episodes:
        steps = tuple(a for a in actions if a[1].isdigit())
        reached += all(oracle(Probe(prefix + steps, k), setting) == v for k, v in goals.items())
    return dict(reached=reached, planned_steps=2 * len(episodes))


def main():
    settings = [(3, 7), (3, 7, 51), (3, 7, 57), (8, 4, 53), (19, 19), "context"]
    bank, report = {}, {}
    for setting in settings:
        model, trace = learn(lambda p: oracle(p, setting))
        key = str(setting)
        report[key] = dict(calls=len(trace), trace=trace)
        if model:
            bank[key] = asdict(model)
    path = ROOT / "candidates.json"
    path.write_text(json.dumps(bank, indent=2) + "\n")
    saved = json.loads(path.read_text())
    seeds = (101, 103, 107)
    tasks = [held(seed*10000+i, d, bool(i % 2)) for seed in seeds
             for d in (2, 5, 12, 24, 48, 96) for i in range(16)]
    episodes = [episode(seed*10000+100*d+t, d, t) for seed in seeds
                for d in (1, 3, 5, 7, 9, 12) for t in range(48, 58)]
    for setting in settings:
        key = str(setting)
        model = Conditional(**saved[key]) if key in saved else None
        baseline = Propagation(model.literal, model.copy) if model else None
        report[key]["direct"] = direct(setting, episodes)
        for name, arm in (("modal", baseline), ("conditional", model)):
            report[key][name] = evaluate(arm, setting, tasks, episodes)
    (ROOT / "results.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")
    for k, row in report.items():
        print(k, row["direct"], row["conditional"]["reached"])


if __name__ == "__main__":
    main()
