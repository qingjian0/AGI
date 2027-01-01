"""Fresh paired confirmation of shared-prediction probes and unmatched rejection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random

from agi_ai.numeric_cognition import (
    Candidate,
    Evidence,
    Mapping,
    Observation,
    Query,
    agreement_probe,
    disagreement_query,
    select_mapping,
)


def main(offset: int = 0, path: Path = Path("experiments/317/runs/confirmation")) -> None:
    rows = []
    for i in range(offset, offset+400):
        rng = Random(417000+i)
        symbols = bytes(rng.sample(range(32, 127), 10))
        values = list(range(10))
        rng.shuffle(values)
        primary = Mapping(symbols, tuple(values))
        a,b,c,d = rng.sample(range(10),4)
        swap = values.copy()
        swap[a],swap[b] = swap[b],swap[a]
        alternate = Mapping(symbols, tuple(swap))
        swap = values.copy()
        swap[c],swap[d] = swap[d],swap[c]
        extra = Mapping(symbols, tuple(swap))
        candidates = (Candidate(primary,0,0), Candidate(alternate,0,0))
        closed = rng.choice((primary,alternate))
        error = [rng.random()<.2 for _ in range(5)]
        qs = [Query(op,x,y,k) for op in "+-" for x in symbols
                  for y in symbols for k in (0,1)]
        rng.shuffle(qs)
        for mode in ("closed", "open"):
            target = closed if mode=="closed" else extra
            for policy in ("disagree", "challenge"):
                pool = tuple(qs)
                chosen = []
                evidence = []
                for step in range(5):
                    if policy=="challenge" and step>=3:
                        q = agreement_probe(candidates,pool,tuple(chosen))
                    else:
                        q = disagreement_query(candidates,pool)
                    assert q is not None
                    pool = tuple(p for p in pool if p!=q)
                    chosen.append(q)
                    other = alternate if closed==primary else primary
                    responder = other if mode=="closed" and error[step] else target
                    result,carry = responder.predict(q)
                    evidence.append(Evidence(str(step),Observation(q,result,carry)))
                s = select_mapping(candidates,tuple(evidence),
                                   reject_unmatched=policy=="challenge")
                rows.append({"world":i,"mode":mode,"policy":policy,
                             "correct":s.mapping==target,
                             "wrong":s.mapping is not None and s.mapping!=target,
                             "reject":s.mapping is None})
    summary = []
    for mode in ("closed","open"):
        for policy in ("disagree","challenge"):
            s = [r for r in rows if (r["mode"],r["policy"])==(mode,policy)]
            summary.append({"mode":mode,"policy":policy,"worlds":len(s),
                            **{key:sum(r[key] for r in s) for key in ("correct","wrong","reject")}})
    path.mkdir(parents=True,exist_ok=True)
    (path/"numeric_challenge.json").write_text(
        json.dumps({"rows":rows,"summary":summary},indent=2)+"\n"
    )
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("experiments/317/runs/confirmation"))
    args = parser.parse_args()
    main(args.offset, args.output)
