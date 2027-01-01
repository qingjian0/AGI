"""PYTHONPATH=src:. python experiments/asc_inference/run.py"""
import json
from collections import Counter
from pathlib import Path
from random import Random

from agi_ai.asc_inference import Active, Stratified
from agi_ai.asc_particles import Particles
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
        mass = agent.positions()
        stats["localized"] += max(mass, key=mass.get) == pos
        stats["actions"] += 1
        action = agent.choose()
        pos = step(cells, pos, action, "EWSN")
        if pos == goal:
            break
    stats["solved"] = int(pos == goal)
    stats["resamples"] = agent.resamples
    stats["restarts"] = agent.restarts
    stats["prior_error"] = sum((.75-int(p in cells))**2 for p in unknown)
    stats["map_error"] = sum((agent.occupancy(p)-int(p in cells))**2 for p in unknown)
    return stats


def main():
    report = {}
    for hidden in (80, 32, 3):
        for model in (Particles, Stratified, Active):
            total = Counter()
            for seed in range(128, 192):
                total.update(episode(seed, hidden, 128, model))
            total["episodes"] = 64
            total["accuracy"] = round(total["localized"]/total["actions"], 4)
            for key in ("prior_error", "map_error"):
                total[key] = round(total[key]/(64*hidden), 5)
            print(hidden, model.__name__, total, flush=True)
            report[f"{hidden}_{model.__name__}"] = total
    (ROOT / "results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
