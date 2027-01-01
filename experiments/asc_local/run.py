"""PYTHONPATH=src:. python experiments/asc_local/run.py"""
import json
from collections import Counter
from pathlib import Path
from random import Random

from agi_ai.asc_local import MapBank
from experiments.asc_world.run import OPEN, scenario, step

ROOT = Path(__file__).parent
SITES = ("A", "B", "C")


def sensor(pos, cells):
    x, y = pos
    return {p: p in cells for p in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)) if p in OPEN}


def alternate(cells, goal):
    # A changed layout with a guaranteed route along the other side of the grid.
    x, y = goal
    path = {(0,j) for j in range(y+1)} | {(i,y) for i in range(x+1)}
    return (OPEN - cells) | path


def stream(seed):
    rng = Random(10000+seed)
    for focus in SITES:
        for _ in range(8):
            yield focus if rng.random() < .75 else rng.choice([s for s in SITES if s != focus])


def trial(seed, capacity, policy, shift):
    cases = {s: scenario(3*seed+i) for i, s in enumerate(SITES)}
    bank = MapBank(OPEN, SITES, capacity, policy)
    visits = Counter()
    stats = Counter()
    requests = stream(seed)
    for _ in range(24):
        selected = bank.prefetch()
        site = next(requests)
        original, changed, cells, pos, goal, _ = cases[site]
        moved = shift and visits[site] >= 3
        if moved:
            cells = alternate(cells, goal)
        nav = bank.start(selected, site)
        visits[site] += 1
        stats["hits"] += bool(nav.prior)
        stats["episodes"] += 1
        visited = {pos}
        for t in range(48):
            action = nav.choose(pos, goal, sensor(pos, cells))
            if action is None:
                break
            bindings = changed if shift and t >= 5 else original
            nxt = step(cells, pos, action, bindings)
            nav.observe(pos, action, nxt)
            stats["actions"] += 1
            stats["revisits"] += nxt != pos and nxt in visited
            visited.add(nxt)
            pos = nxt
            if pos == goal:
                break
        stats["solved"] += pos == goal
        stats["corrections"] += nav.corrections
        stats["invalidations"] += nav.invalidations
        stats["binding_resets"] += nav.world.resets
        bank.finish(site, nav)
    return stats


def main():
    report = {}
    for shift in (False, True):
        group = report["shift" if shift else "stable"] = {}
        for label, cap, policy in (("cold",0,"fixed"), ("fixed",1,"fixed"),
                                   ("lru",1,"lru"), ("decay",1,"decay"), ("all",3,"fixed")):
            total = Counter()
            for seed in range(32):
                total.update(trial(seed, cap, policy, shift))
            assert total["episodes"] == 768
            if not shift:
                assert not total["corrections"] and not total["binding_resets"]
            group[label] = total
            print(shift, label, dict(total), flush=True)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
