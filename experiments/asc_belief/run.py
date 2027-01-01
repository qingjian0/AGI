"""PYTHONPATH=src:. python experiments/asc_belief/run.py"""
import json
from collections import Counter
from pathlib import Path
from random import Random

from agi_ai.asc_belief import Belief
from experiments.asc_world.run import OPEN, scenario, step

ROOT = Path(__file__).parent


def episode(seed, noise, bonus, repeat):
    rng = Random(seed+3000)
    _, _, cells, _, goal, _ = scenario(seed)
    unknown = rng.sample(sorted(OPEN-{goal}), 3)
    agent = Belief(cells.difference(unknown), unknown, goal, noise)
    reachable = {goal}
    queue = [goal]
    for p in queue:
        for a in range(4):
            q = step(cells, p, a, "EWSN")
            if q not in reachable:
                queue.append(q)
                reachable.add(q)
    pos = rng.choice(sorted(reachable-{goal}))
    action = None
    counts = Counter()
    for t in range(32):
        reading = 0
        for a in range(4):
            free = step(cells, pos, a, "EWSN") != pos
            reading |= int(free ^ (rng.random() < noise)) << a
        agent.update(reading, action)
        loc = agent.marginal(1)
        right = max(loc, key=loc.get) == pos
        counts["localized"] += right
        if t == 0:
            counts["initial"] += right
        counts["actions"] += 1
        action = agent.choose(bonus, repeat)
        pos = step(cells, pos, action, "EWSN")
        if pos == goal:
            break
    maps = agent.marginal(0)
    counts["map_exact"] = int(agent.maps[max(maps, key=maps.get)] == cells)
    counts["solved"] = int(pos == goal)
    return counts


def main():
    report = {}
    for noise in (0., .1):
        for bonus, repeat in ((0., 0.), (2., 0.), (2., 1.)):
            stats = Counter()
            for seed in range(128):
                stats.update(episode(seed, noise, bonus, repeat))
            stats["episodes"] = 128
            key = f"noise={noise},bonus={bonus},repeat={repeat}"
            print(key, stats, flush=True)
            report[key] = stats
    for noise in (0., .1):
        stats = Counter()
        for seed in range(128, 256):
            stats.update(episode(seed, noise, 2., 1.))
        stats["episodes"] = 128
        report[f"holdout_noise={noise}"] = stats
        print("holdout", noise, stats)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
