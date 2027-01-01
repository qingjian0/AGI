"""Lesson 121: symbolic rule synthesis from Boolean observations (CPU, stdlib)."""
import argparse
import json
import random
from collections import Counter

N = 16
FULL = (1 << N) - 1
OPS = (("&", int.__and__), ("|", int.__or__), ("^", int.__xor__))


def build_grammar():
    # Each mask represents a function on the 16 inputs of four Boolean variables.
    base = [(0, "0"), (FULL, "1")]
    for j, name in enumerate("abcd"):
        mask = sum(((x >> j) & 1) << x for x in range(N))
        base.extend([(mask, name), (FULL ^ mask, "~" + name)])
    rules = {mask: (0, name) for mask, name in base}
    layers = [dict(rules)]
    for cost in (1, 2):
        layer = {}
        for left_cost in range(cost):
            right_cost = cost - 1 - left_cost
            for lm, (_, le) in layers[left_cost].items():
                for rm, (_, re) in layers[right_cost].items():
                    for op, fn in OPS:
                        m = fn(lm, rm)
                        if m in rules:
                            continue
                        expr = "(" + le + op + re + ")"
                        if m not in layer or expr < layer[m][1]:
                            layer[m] = (cost, expr)
        rules.update(layer)
        layers.append(layer)
    return rules, layers


def compatible(rules, observations):
    return [m for m in rules if all(((m >> x) & 1) == y for x, y in observations)]


def choose_rule(rules, observations, candidates):
    if candidates:
        return min(candidates, key=lambda m: rules[m])
    # Explicit fallback when shallow grammar cannot fit the observations.
    return min(rules, key=lambda m: (
        sum(((m >> x) & 1) != y for x, y in observations), rules[m]))


def active_point(candidates, remaining, rng):
    # Maximizes the smaller label partition, equivalent to binary entropy.
    values = {x: min(sum((m >> x) & 1 for m in candidates),
                     sum(1 - ((m >> x) & 1) for m in candidates))
              for x in remaining}
    best = max(values.values())
    return rng.choice([x for x in remaining if values[x] == best])


def evaluate(seed, tasks):
    rng = random.Random(seed)
    rules, layers = build_grammar()
    shallow = {m: v for m, v in rules.items() if v[0] <= 1}
    targets = rng.sample(sorted(layers[2]), min(tasks, len(layers[2])))
    records = []
    for target in targets:
        order = list(range(N))
        rng.shuffle(order)
        for method in ("shallow_random", "deep_random", "deep_active"):
            local_rng = random.Random(rng.getrandbits(64))
            grammar = shallow if method == "shallow_random" else rules
            obs = []
            remaining = list(range(N))
            for step in range(1, 13):
                if method == "deep_active" and step > 2:
                    x = active_point(compatible(grammar, obs), remaining, local_rng)
                else:
                    x = order[step - 1]
                remaining.remove(x)
                obs.append((x, (target >> x) & 1))
                if step in (4, 6, 8, 10, 12):
                    cs = compatible(grammar, obs)
                    pred = choose_rule(grammar, obs, cs)
                    correct = sum(((pred >> z) & 1) == ((target >> z) & 1)
                                  for z in remaining)
                    records.append(dict(seed=seed, method=method, n=step,
                        exact=int(pred == target), correct=correct,
                        heldout=len(remaining), candidates=len(cs),
                        consistent=int(bool(cs))))
    return records, [len(layer) for layer in layers]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", default="native_cognition_121_results.json")
    args = parser.parse_args()
    rules, layers = build_grammar()
    assert all(m in rules for layer in layers for m in layer)
    assert len(set().union(*(set(l) for l in layers))) == len(rules)
    assert all(m in compatible(rules, [(x, (m >> x) & 1) for x in range(N)])
               for m in list(layers[2])[:5])
    rows = []
    for seed in range(args.seeds):
        records, counts = evaluate(seed, args.tasks)
        rows.extend(records)
    summary = []
    for method in ("shallow_random", "deep_random", "deep_active"):
        for n in (4, 6, 8, 10, 12):
            r = [v for v in rows if v["method"] == method and v["n"] == n]
            summary.append(dict(method=method, observations=n, trials=len(r),
                exact_rate=sum(v["exact"] for v in r) / len(r),
                heldout_accuracy=sum(v["correct"] for v in r) / sum(v["heldout"] for v in r),
                consistency_rate=sum(v["consistent"] for v in r) / len(r),
                mean_candidates=sum(v["candidates"] for v in r) / len(r)))
    result = dict(grammar_cost_layers=counts, seeds=args.seeds,
                  requested_tasks_per_seed=args.tasks, summary=summary)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
