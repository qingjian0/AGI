"""PYTHONPATH=src:. python experiments/asc_effects/run.py"""
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

from agi_ai.asc_effects import identify, regress
from experiments.asc_world.run import OPEN, scenario, step

ROOT = Path(__file__).parent


def execute(pos, actions, cells):
    for action in actions:
        nxt = step(cells, pos, action, "EWSN")
        if nxt == pos:
            return None
        pos = nxt
    return pos


def main():
    stats = Counter()
    library = json.loads((ROOT.parent / "asc_skills/skills.json").read_text())
    actions = [tuple(seq) for seq, _ in library] + [(a,) for a in range(4)]
    arena = {(i,j) for i in range(-6,7) for j in range(-6,7)}

    def probe(seq, blocked):
        stats["probes"] += 1
        return execute((0,0), seq, arena-blocked)

    bank = [identify(seq, probe) for seq in actions]
    records = [dict(actions=s.actions, required=sorted(s.required), delta=s.delta) for s in bank]
    (ROOT / "contracts.json").write_text(json.dumps(records, indent=2)+"\n")
    naive = [replace(s, required=frozenset()) for s in bank]
    report = {"calibration": stats}
    rng = Random(42)
    for name, skills in (("primitive", bank[-4:]), ("delta_only", naive), ("contracts", bank), ("shortest", bank)):
        counts = Counter()
        for seed in range(896, 1152):
            _, _, free, start, goal, optimum = scenario(seed)
            plan = regress(start, goal, free, skills, shortest=name == "shortest")
            assert plan is not None
            pos = start
            counts["episodes"] += 1
            counts["planned_calls"] += len(plan)
            counts["planned_steps"] += sum(len(s.actions) for s in plan)
            counts["composed"] += sum(len(s.actions)>1 for s in plan) >= 2
            for skill in plan:
                pos = execute(pos, skill.actions, free)
                if pos is None:
                    break
            counts["solved"] += pos == goal
            if name == "shortest":
                assert pos == goal and sum(len(s.actions) for s in plan) == optimum
            if name == "primitive":
                assert len(plan) == optimum
            if name == "contracts":
                assert pos == goal
                for s in bank[:-4]:
                    origin = rng.choice(sorted(free))
                    result = execute(origin, s.actions, free)
                    predicted = None if s.missing(origin, free) else tuple(
                        x+y for x,y in zip(origin, s.delta))
                    stats["checks"] += 1
                    stats["blocked"] += result is None
                    assert result == predicted
        report[name] = counts
    assert regress((0,0), (2,0), {(0,0),(2,0)}, bank) is None
    print(report)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
