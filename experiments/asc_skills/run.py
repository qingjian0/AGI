"""PYTHONPATH=src:. python experiments/asc_skills/run.py"""
import json
from collections import Counter
from pathlib import Path
from random import Random

from agi_ai.asc_skills import Controller, mine
from experiments.asc_local.run import sensor
from experiments.asc_world.run import OPEN, scenario, step

ROOT = Path(__file__).parent


def episode(seed, skills=(), chunk=None):
    _, _, cells, pos, goal, _ = scenario(seed)
    nav = Controller(OPEN, skills, chunk)
    trace = []
    for _ in range(48):
        a = nav.choose(pos, goal, sensor(pos, cells))
        if a is None:
            break
        nxt = step(cells, pos, a, "EWSN")
        assert nxt != pos
        pos = nxt
        trace.append(a)
        if not nav.pending:
            assert pos == nav.waypoint
        if pos == goal:
            break
    nav.stats.update(actions=len(trace), solved=int(pos == goal), episodes=1)
    return nav.stats, trace


def main():
    traces = []
    for seed in range(256, 384):
        stats, trace = episode(seed, chunk=1)
        if stats["solved"]:
            traces.append(trace)
    library = mine(traces)
    path = ROOT / "skills.json"
    path.write_text(json.dumps(list(library.items()), indent=2)+"\n")
    skills = [tuple(seq) for seq, _ in json.loads(path.read_text())]
    rng = Random(42)
    shuffled = [tuple(rng.randrange(4) for _ in s) for s in skills]
    report = {"training_successes": len(traces)}
    for name, bank, chunk in (("single", (), 1), ("random", shuffled, None),
                              ("learned", skills, None), ("fixed6", (), 6),
                              ("full_path", (), 81), ("hybrid", skills, 81)):
        totals = Counter()
        for seed in range(384, 640):
            totals.update(episode(seed, bank, chunk)[0])
        report[name] = totals
    for name, bank in (("holdout_cache", ()), ("holdout_hybrid", skills)):
        totals = Counter()
        for seed in range(640, 896):
            totals.update(episode(seed, bank, 81)[0])
        report[name] = totals
    print(report)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
