"""Compare anytime decoding with two fixed confidence-valid baselines."""
import json
from functools import cache
from math import comb
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from agi_ai.adaptive_doubling import discover_adaptive
from agi_ai.doubling_discovery import discover_by_doubling
from agi_ai.mapping_discovery import Discovery
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration

SEEDS = (13, 29, 47, 71, 101)


@cache
def binomial_reps(n, u, alpha=.008):
    # Smallest odd count with upper-tail bound using stochastic domination
    # by independent Bernoulli(u) on incorrect-response indicators.
    if u == 0:
        return 1
    for t in range(1, 4000, 2):
        tail = sum(comb(t, j)*u**j*(1-u)**(t-j) for j in range(t//2+1, t+1))
        if tail <= alpha/(2*n-1):
            return t
    raise ValueError("unavailable repetition bound")


class StopTrial(Exception):
    pass


def discover_exact_fixed(symbols, observe, calibration, *, budget):
    repeats = binomial_reps(len(symbols), calibration.upper_noise)
    calls = completed = 0

    def vote(q):
        nonlocal calls, completed
        if calls+repeats > budget:
            raise StopTrial("budget_exhausted")
        counts = {}
        for _ in range(repeats):
            ans = observe(q)
            calls += 1
            key = (ans.result, ans.carry)
            counts[key] = counts.get(key, 0)+1
        value, count = max(counts.items(), key=lambda p: p[1])
        if count <= repeats//2:
            raise StopTrial("no_majority")
        completed += 1
        return Observation(q, *value)

    try:
        result = discover_by_doubling(symbols, vote, Calibration(0, 0),
                                      budget=2*len(symbols)-1)
    except StopTrial as e:
        return Discovery(None, completed, calls, repeats, str(e))
    return Discovery(result.mapping, completed, calls, repeats, result.reason)


def trial(n, seed, noise, bound, budget, method):
    vals = list(range(n))
    Random(seed).shuffle(vals)
    truth = Mapping(bytes(range(n)), tuple(vals))

    @cache
    def response(q):
        return truth.predict(q)

    @cache
    def stream(q):
        return Random((seed << 32)+(q.left << 16)+q.right)

    def observe(q):
        v, c = response(q)
        r = stream(q)
        if r.random() < noise:
            if r.randrange(2):
                c = 1-c
            else:
                v = (v+r.randrange(1,n)) % n
        return Observation(q, v, c)

    start = perf_counter()
    res = method(truth.symbols, observe, Calibration(bound, 0), budget=budget)
    return {"n": n, "seed": seed, "noise": noise, "bound": bound, "budget": budget,
            "method": method.__name__, "correct": res.mapping == truth,
            "wrong": res.mapping not in (truth, None), "reason": res.reason,
            "observations": res.observations, "queries": res.unique_queries,
            "seconds": perf_counter()-start}


def systematic(n, seed, method):
    values = list(range(n))
    Random(seed).shuffle(values)
    truth = Mapping(bytes(range(n)), tuple(values))
    values[0], values[1] = values[1], values[0]
    fake = Mapping(truth.symbols, tuple(values))
    result = method(truth.symbols, lambda q: Observation(q, *fake.predict(q)),
                    Calibration(.2, 0), budget=250000)
    return {"n": n, "seed": seed, "method": method.__name__,
            "accepted_wrong": result.mapping not in (None, truth),
            "recovered_fake": result.mapping == fake,
            "observations": result.observations}


def main():
    methods = (discover_by_doubling, discover_exact_fixed, discover_adaptive)
    sizes = (10, 32, 128, 256)
    regimes = ((.05, .2), (.2, .2), (.35, .35), (.49, .2))
    rows = [trial(n,s,p,u,b,m) for n in sizes for s in SEEDS for p,u in regimes
            for b in (4096,250000) for m in methods]
    failures = [systematic(n,s,m) for n in (32,256) for s in SEEDS for m in methods]
    # Unqueried subtraction cell violates family but cannot alter discovery.
    truth = Mapping(b"0123", (0,1,2,3))
    hidden = Query("-", ord("1"), ord("0"), 0)
    def inconsistent(q):
        v,c = truth.predict(q)
        return Observation(q,v,1-c if q == hidden else c)
    res = discover_adaptive(truth.symbols,inconsistent,Calibration(0,0))
    assert res.mapping == truth and res.mapping.predict(hidden) != (
        inconsistent(hidden).result, inconsistent(hidden).carry)
    Path(__file__).with_name("results.json").write_text(json.dumps(
        {"rows":rows,"systematic":failures,"hidden_cell_accepted":True},indent=2)+"\n")
    for n in sizes:
        for p,u in regimes:
            for b in (4096,250000):
                print(n,p,u,b,[(m.__name__,sum(r["correct"] for r in subset),
                      sum(r["wrong"] for r in subset),
                      round(mean(r["observations"] for r in subset),1))
                      for m in methods if (subset := [
                          r for r in rows if (r["n"],r["noise"],r["bound"],r["budget"],r["method"])
                          == (n,p,u,b,m.__name__)])],flush=True)


if __name__ == "__main__":
    main()
