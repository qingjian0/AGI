"""Paired, budget-matched numeric coordinate discovery and counterexamples."""
import json
from functools import cache
from pathlib import Path
from random import Random
from time import perf_counter

from agi_ai.doubling_discovery import discover_by_doubling
from agi_ai.mapping_discovery import discover_mapping
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration

SEEDS = (13, 29, 47, 71, 101)


def trial(n, seed, noise, budget, method):
    generator = Random(seed)
    values = list(range(n))
    generator.shuffle(values)
    truth = Mapping(bytes(range(n)), tuple(values))

    @cache
    def response(q):
        return truth.predict(q)

    @cache
    def stream(q):
        # Independent per-query streams matched between methods.
        return Random((seed << 32) + (q.left << 16) + q.right)

    def observe(q):
        value, carry = response(q)
        rng = stream(q)
        if rng.random() < noise:
            if rng.randrange(2):
                carry = 1-carry
            else:
                value = (value + rng.randrange(1, n)) % n
        return Observation(q, value, carry)

    start = perf_counter()
    out = method(truth.symbols, observe, Calibration(.2 if noise else 0, 0), budget=budget)
    return {"size": n, "seed": seed, "noise": noise, "budget": budget, "method": method.__name__,
                "observations": out.observations, "unique_queries": out.unique_queries,
                "correct": out.mapping == truth, "wrong": out.mapping not in (None, truth),
                "reason": out.reason, "repetitions": out.repetitions,
                "seconds": round(perf_counter()-start, 6)}


def out_of_family(n, seed):
    vals = list(range(n))
    Random(seed).shuffle(vals)
    truth = Mapping(bytes(range(n)), tuple(vals))
    unit = truth.symbols[truth.values.index(1)]
    untested = [Query("+", a, b, 0) for a in truth.symbols for b in truth.symbols
                if a != b and b != unit]
    bad = Random(seed+1).choice(untested)

    def observe(q):
        v, c = truth.predict(q)
        # Single corrupted cell; violates even commutativity for some pairs.
        return Observation(q, v, 1-c if q == bad else c)

    mapping = discover_by_doubling(truth.symbols, observe, Calibration(0, 0)).mapping
    return {"size": n, "seed": seed, "corrupted": [bad.left, bad.right],
                "accepted": mapping is not None,
                "wrong_on_hidden_cell": mapping is not None and
                mapping.predict(bad) != (observe(bad).result, observe(bad).carry),
                "fraction_mismatching": 1/n**2}


def run():
    rows = [trial(size, seed, noise, budget, method)
            for size in (10, 32, 64, 128, 256)
            for seed in SEEDS for noise in (0, .1) for budget in (4096, 250000)
            for method in (discover_mapping, discover_by_doubling)]
    negatives = [out_of_family(n, seed) for n in (10, 32, 64, 128, 256) for seed in SEEDS]
    return {"rows": rows, "out_of_family": negatives,
                "assumptions": "Known radix, operation, carry; supplied error upper bound. "
                            "Random errors independent per query and repeat; no training."}


if __name__ == "__main__":
    results = run()
    path = Path(__file__).with_name("results.json")
    path.write_text(json.dumps(results, indent=2)+"\n")
