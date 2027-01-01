"""CPU pilot: frozen rule fitting, validation, serialization and held scoring."""
import json
from dataclasses import asdict
from pathlib import Path
from random import Random

from agi_ai.asc_active import Probe, challenge, compile_probes, explore, transfer_challenge
from agi_ai.asc_growth import Propagation, chain, induce
from agi_ai.asc_induction import fit, predict

ROOT = Path(__file__).parent


def simulate(probe, setting):
    # Independent evaluator walks backward from each observed name.
    values, links = {}, {}
    for dst, src in probe.writes:
        if src.isdigit():
            value = src[0]
            links.pop(dst, None)
        else:
            value = values[src]
            links[dst] = src
        radius = setting[int(not src.isdigit())]
        if len(setting) == 3 and value == setting[2]:
            radius = 0
        values[dst] = value
        for key in values:
            node = key
            for _ in range(radius):
                if node not in links:
                    break
                node = links[node]
                if node == dst:
                    values[key] = value
                    break
    return values[probe.query]


def held(seed, depth, copy):
    rng = Random(seed)
    names = [b"zz" + bytes([97+i//26, 97+i%26])
             for i in rng.sample(range(676), depth + 4)]
    a, b, c = (bytes([i]) for i in rng.sample(range(52, 58), 3))
    spare, source, fork, *path = names
    writes = [(source, b), (spare, c), (path[0], a)]
    writes.extend(zip(path[1:], path[:-1]))
    writes.append((fork, rng.choice(path)))
    # Replace an existing dependency, then mutate the disconnected old parent.
    pivot = rng.randrange(depth)
    writes.extend([(path[pivot], spare), (path[pivot], path[pivot-1] if pivot else a),
                   (spare, a), (path[0], source if copy else b)])
    return Probe(tuple(writes), rng.choice([path[-1], path[-1], fork, path[pivot]]))


def score(tasks, setting, answer):
    counts = dict(correct=0, wrong=0, reject=0)
    for task in tasks:
        out = answer(task)
        counts["reject" if out is None else
               "correct" if out == simulate(task, setting) else "wrong"] += 1
    return counts


def main():
    rules = fit([(b"x=8;y=x;?y", 56)])
    table = compile_probes(rules)
    check = transfer_challenge(rules)
    bank, results, pilot = {}, {}, {}
    settings = [(1, 1), (2, 2), (3, 7), (8, 4), (15, 15), (19, 19),
                (3, 7, 51), (3, 7, 57)]
    for setting in settings:
        def observe(task):
            return simulate(task, setting)

        old, _ = explore(rules, table, observe, budget=2)
        old = challenge(old, check, observe)
        candidate, trace = induce(rules, observe)
        validation = [chain(d, c, b"2", b"3") for c in (False, True)
                      for d in (1, 2, 3, 5, 9, 16)]
        key = str(len(results))
        coverage = [chain(1, c, bytes([48 + (digit + 1) % 10]), bytes([48 + digit]))
                    for c in (False, True) for digit in range(10)]
        checks = []
        for panel in (validation, coverage):
            if candidate is None or (checks and not all(checks[0])):
                checks.append([])
            else:
                checks.append([candidate.execute(p) == observe(p) for p in panel])
        if checks[0] and all(checks[0]):
            pilot[key] = candidate
            if all(checks[1]):
                bank[key] = asdict(candidate)
        results[key] = dict(environment=setting, trace=trace, accepted=key in bank,
                            checks=checks, calls=len(trace)+sum(map(len, checks)),
                            old_rules=[asdict_flags(r) for r in old])
    path = ROOT / "skills.json"
    path.write_text(json.dumps(bank, indent=2) + "\n")
    restored = json.loads(path.read_text())
    tasks = [held(seed * 10000 + i, d, bool(i % 2))
             for seed in (13, 29, 47) for d in (2, 5, 12, 24, 48, 96)
             for i in range(16)]
    for key, row in results.items():
        old = [r for r in rules if asdict_flags(r) in row["old_rules"]]
        row["asc3"] = score(tasks, row["environment"],
                            lambda p: predict(p.render(rules[0]), old, remap=False))
        row["before_coverage"] = score(tasks, row["environment"],
                                       pilot[key].execute if key in pilot else lambda p: None)
        fn = Propagation(**restored[key]).execute if key in restored else lambda p: None
        row["asc4"] = score(tasks, row["environment"], fn)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def asdict_flags(rule):
    return [rule.first, rule.aliases]


if __name__ == "__main__":
    main()
