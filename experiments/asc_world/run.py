"""PYTHONPATH=src python experiments/asc_world/run.py"""
import json
from collections import Counter, deque
from pathlib import Path
from random import Random

from agi_ai.asc_world import World, predict

ROOT = Path(__file__).parent
OPEN = {(x,y) for x in range(9) for y in range(9)}


def step(cells, pos, action, bindings):
    x, y = pos
    dest = {"N": (x,y-1), "S": (x,y+1), "W": (x-1,y), "E": (x+1,y)}[bindings[action]]
    return dest if dest in cells else pos


def scenario(seed):
    rng = Random(seed)
    original = rng.sample("NSWE", 4)
    changed = original[:]
    while changed == original:
        changed = rng.sample("NSWE", 4)
    start = (0,0)
    while True:
        cells = {p for p in sorted(OPEN) if rng.random() > .25} | {start}
        # Independent distance oracle used only to construct and score cases.
        dist = {start: 0}
        queue = deque([start])
        while queue:
            pos = queue.popleft()
            for a in range(4):
                nxt = step(cells, pos, a, "NSWE")
                if nxt not in dist:
                    dist[nxt] = dist[pos]+1
                    queue.append(nxt)
        goals = sorted(p for p in dist if dist[p] >= 10)
        if goals:
            goal = rng.choice(goals)
            return original, changed, cells, start, goal, dist[goal]


def calibrate(original):
    world = World()
    pos = (4,4)
    for _ in range(3):
        a = world.choose(OPEN, pos, (8,8))
        nxt = step(OPEN, pos, a, original)
        world.observe(OPEN, pos, a, nxt)
        pos = nxt
    assert len(world.models) == 1
    return world.models


def episode(case, prior, mode, seed, condition):
    original, changed, cells, pos, goal, optimum = case
    switch = {"stable": None, "changed": 0, "midway": 5}[condition]
    world = World(prior) if mode in ("frozen", "adaptive") else World()
    rng = Random(seed+100000) if mode == "random" else None
    errors = 0
    limit = optimum+8
    for t in range(1, limit+1):
        bindings = changed if switch is not None and t > switch else original
        a = world.choose(cells, pos, goal, rng)
        expected = predict(cells, pos, a, world.models[0])
        nxt = step(cells, pos, a, bindings)
        errors += expected != nxt
        if mode != "frozen":
            world.observe(cells, pos, a, nxt)
        pos = nxt
        if pos == goal:
            break
    return Counter(success=int(pos == goal), actions=t, errors=errors,
                   resets=world.resets, optimal=int(pos == goal and t == optimum))


def main():
    report = {}
    for condition in ("stable", "changed", "midway"):
        totals = {k: Counter() for k in ("frozen", "adaptive", "cold", "random")}
        for seed in range(256):
            case = scenario(seed)
            prior = calibrate(case[0])
            for mode, counts in totals.items():
                counts.update(episode(case, prior, mode, seed, condition))
        if condition == "stable":
            assert totals["adaptive"]["optimal"] == 256
            assert totals["adaptive"]["errors"] == 0
        report[condition] = totals
    output = json.dumps(report, indent=2)
    (ROOT / "results.json").write_text(output+"\n")
    print(output)


if __name__ == "__main__":
    main()
