"""Run with PYTHONPATH=src:. python experiments/asc_routing/run.py"""
import json
from functools import cache
from pathlib import Path
from random import Random

from agi_ai.asc_abstraction import unpack
from agi_ai.asc_extension import run
from agi_ai.asc_routing import Router, search
from experiments.asc_synthesis.run import TRAIN, TEST, endpoint

ROOT = Path(__file__).parent
ARCHIVE, _ = unpack(json.loads((ROOT.parent / "asc_abstraction/memory.json").read_text()))
RULES = (
    lambda a,b,c: min((a*b+c)%11, a),
    lambda a,b,c: max(abs((a*b+c)%11-a), b),
    lambda a,b,c: abs(max((a*b+c)%11, 3)-b),
)


@cache
def outcome(active, task):
    # Deterministic simulator memoization only. Every replay pays full logical cost.
    rule = RULES[task]
    result = search(ARCHIVE, active, TRAIN, lambda p: endpoint(p, rule))
    return result


def stream(seed):
    rng = Random(seed)
    for focus in (0, 1, 2, 0):
        for _ in range(40):
            yield focus if rng.random() < .75 else rng.choice([i for i in range(3) if i != focus])


def benchmark(capacity, policy):
    total = retries = probes = scanned = solved = 0
    phase_misses = [0]*4
    for seed in range(32):
        router = Router(ARCHIVE, capacity, policy)
        for t, task in enumerate(stream(seed)):
            active = router.select()
            result = outcome(active, task)
            expr = result["expr"]
            router.observe(expr)
            total += 1
            retries += result["retry"]
            phase_misses[t//40] += result["retry"]
            probes += result["probes"]
            scanned += result["scanned"]
            if expr is not None and all(run(expr, *x) == RULES[task](*x) for x in TEST):
                solved += 1
    return dict(tasks=total, solved=solved, retries=retries, phase_retries=phase_misses,
                first_pass=round(1-retries/total, 4), probes_per_task=round(probes/total, 2),
                scans_per_task=round(scanned/total, 2))


def main():
    report = {f"{cap}_{policy}": benchmark(cap, policy)
              for cap in (1, 2) for policy in ("fixed", "frequency", "lru", "decay")}
    report["full"] = benchmark(3, "fixed")
    for key, value in report.items():
        print(key, value)
        assert value["solved"] == value["tasks"]
    (ROOT / "results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
