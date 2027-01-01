"""Paired, deterministic CPU pilot. No gradient updates."""
from collections import Counter
import json
from pathlib import Path
from random import Random

from agi_ai.asc_active import Probe, challenge, compile_probes, explore, transfer_challenge
from agi_ai.asc_induction import fit, predict


def oracle(program, mode):
    # Independent forward propagation of changed values along active dependencies.
    values, parents = {}, {}
    for dst, src in program.writes:
        if mode == "first" and dst in values:
            continue
        parents.pop(dst, None)
        if src.isdigit():
            values[dst] = src[0]
        else:
            values[dst] = values[src]
            if mode in ("live", "one_hop"):
                parents[dst] = src
        frontier = [dst]
        while frontier:
            nxt = []
            for child, parent in parents.items():
                if parent in frontier:
                    values[child] = values[parent]
                    nxt.append(child)
            if mode == "one_hop":
                break
            frontier = nxt
    return values[program.query]


def held(seed, depth):
    rng = Random(seed)
    names = [b"zz" + bytes([97 + i // 26, 97 + i % 26])
             for i in rng.sample(range(676), depth + 1)]
    a, b, c = (bytes([i]) for i in rng.sample(range(50, 58), 3))
    # Three distinct endpoint answers: first write, snapshot, live reference.
    writes = [(names[-1], a), (names[0], b)]
    writes.extend(zip(names[1:], names[:-1]))
    writes.append((names[0], c))
    return Probe(tuple(writes), names[-1])


def main():
    summary, examples = {}, {}
    for reverse in (False, True):
        demo = b"8=x;x=y;?y" if reverse else b"x=8;y=x;?y"
        rules = fit([(demo, ord("8"))])
        table = compile_probes(rules)
        probe = transfer_challenge(rules)
        for seed in (13, 29, 47):
            for i in range(32):
                key = 10000 * seed + i
                tasks = [held(key + 1000*d, d) for d in (2, 12, 96)]
                for mode in ("first", "snapshot", "live", "one_hop"):
                    for policy, budget in (("active", 0), ("random", 1), ("active", 1),
                                           ("random", 2), ("active", 2), ("challenge", 3)):
                        label = f"{mode}/{policy}/{budget}"
                        counts = summary.setdefault(label, Counter())
                        remaining, trace = explore(
                            rules, table, lambda p: oracle(p, mode),
                            budget=min(budget, 2), policy="active" if policy == "challenge" else policy,
                            seed=key)
                        if policy == "challenge":
                            remaining = challenge(remaining, probe, lambda p: oracle(p, mode))
                            counts["queries"] += 1
                            counts["empty"] += int(not remaining)
                        counts["sessions"] += 1
                        counts["queries"] += len(trace)
                        counts["unique"] += int(len(remaining) == 1)
                        for task in tasks:
                            answer = predict(task.render(rules[0]), remaining, remap=False)
                            truth = oracle(task, mode)
                            counts["reject" if answer is None else
                                   "correct" if answer == truth else "wrong"] += 1
                        if policy == "active" and budget == 2 and not reverse:
                            examples.setdefault(mode, trace)
    result = dict(initial_rules=len(rules), probes=len(table),
                  challenge_reverse=probe.render(rules[0]).decode(), sample_traces=examples, summary=summary)
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
