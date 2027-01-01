"""Counterexample: the true mapping may be outside the given candidate set."""

from __future__ import annotations

import json
from pathlib import Path
from random import Random

from agi_ai.numeric_cognition import (
    Candidate,
    Evidence,
    Mapping,
    Observation,
    Query,
    disagreement_query,
    select_mapping,
)


def run() -> None:
    rows = []
    for i in range(400):
        rng = Random(317999 + i)
        symbols = bytes(rng.sample(range(32, 127), 10))
        values = list(range(10))
        rng.shuffle(values)
        m = Mapping(symbols, tuple(values))
        a, b, c, d = rng.sample(range(10), 4)
        swap = values.copy()
        swap[a], swap[b] = swap[b], swap[a]
        alternative = Mapping(symbols, tuple(swap))
        # Target differs from both known candidates in a separate pair.
        hidden = values.copy()
        hidden[c], hidden[d] = hidden[d], hidden[c]
        target = Mapping(symbols, tuple(hidden))
        candidates = (Candidate(m, 0, 0), Candidate(alternative, 0, 0))
        all_q = tuple(Query(op, x, y, bit) for op in "+-" for x in symbols
                      for y in symbols for bit in (0, 1))
        for strategy in ("random", "disagreement"):
            pool = tuple(rng.sample(list(all_q), len(all_q)))
            evidence = []
            for j in range(5):
                q = pool[0] if strategy == "random" else disagreement_query(candidates, pool)
                assert q is not None
                result, carry = target.predict(q)
                evidence.append(Evidence(str(j), Observation(q, result, carry)))
                pool = tuple(z for z in pool if z != q)
            for margin in (1, 3):
                s = select_mapping(candidates, tuple(evidence), min_margin=margin)
                rows.append({"world": i, "strategy": strategy, "margin": margin,
                                 "false_accept": s.mapping is not None,
                                 "groups": s.independent_groups})
    summaries = []
    for strategy in ("random", "disagreement"):
        for margin in (1, 3):
            r = [x for x in rows if x["strategy"] == strategy and x["margin"] == margin]
            summaries.append({"strategy": strategy, "margin": margin, "worlds": len(r),
                                  "false_accept": sum(x["false_accept"] for x in r)})
    Path("experiments/317/runs/main").mkdir(parents=True, exist_ok=True)
    (Path("experiments/317/runs/main")/"numeric_open_set.json").write_text(
        json.dumps({"rows": rows, "summary": summaries}, indent=2)+"\n"
    )
    print(summaries)


if __name__ == "__main__":
    run()
