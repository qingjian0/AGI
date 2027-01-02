"""PYTHONPATH=src:. python experiments/asc_risk/run.py"""
import json
from collections import Counter
from pathlib import Path
from random import Random

from agi_ai.asc_temporal import Temporal
from agi_ai.asc_risk import Risk
from agi_ai.asc_effects import Contract
from functools import partial
from experiments.asc_world.run import OPEN, scenario, step

ROOT = Path(__file__).parent


def episode(seed, hidden, cap, model):
    _, _, cells, _, goal, _ = scenario(seed)
    unknown = Random(seed+9000).sample(sorted(OPEN-{goal}), hidden)
    agent = model(cells.difference(unknown), unknown, goal, .1, cap, seed+8000)
    reached = {goal}
    queue = [goal]
    for p in queue:
        for a in range(4):
            q = step(cells, p, a, "EWSN")
            if q not in reached:
                queue.append(q)
                reached.add(q)
    rng = Random(seed+3000)
    pos = rng.choice(sorted(reached-{goal}))
    action = None
    stats = Counter()

    for t in range(48):
        reading = 0
        for a in range(4):
            clear = step(cells, pos, a, "EWSN") != pos
            reading |= int(clear ^ (rng.random() < .1)) << a
        agent.update(reading, action)
        assert len(agent.pool) <= cap
        action = agent.choose()
        assert agent.visits.total() == t+1 and min(agent.visits.values()) >= 0
        nxt = step(cells, pos, action, "EWSN")
        stats["collisions"] += nxt == pos
        stats["actions"] += 1
        pos = nxt
        if pos == goal:
            break
    stats["solved"] += pos == goal
    stats.update(getattr(agent, "stats", {}))
    return stats


def main():
    records = json.loads((ROOT.parent / "asc_effects/contracts.json").read_text())
    skills = [Contract(tuple(s["actions"]), frozenset(map(tuple,s["required"])),
                       tuple(s["delta"])) for s in records]
    report = {}
    for name, model in (("temporal", Temporal),
                        ("unchecked", partial(Risk, skills=skills, threshold=0)),
                        ("risk", partial(Risk, skills=skills))):
        totals = Counter()
        for seed in range(1152, 1184):
            totals.update(episode(seed, 80, 128, model))
        totals["episodes"] = 32
        report[name] = totals
        print(name, totals, flush=True)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
