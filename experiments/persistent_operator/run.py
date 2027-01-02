"""Matched posterior propagation, exact fixed vs independently resampled."""
import json
import math
import random
from itertools import product
from pathlib import Path

from agi_ai.persistent_operator import endpoint_distribution, resampled_distribution

N = 7
FAMILY = tuple(tuple((a*x+b) % N for x in range(N))
               for a, b in product(range(N), repeat=2))


def evaluate():
    rows = []
    for seed in (1103, 1109, 1117, 1123, 1129):
        for nonlinear in (False, True):
            for support in (1, 2):
                rng = random.Random(seed)
                scores = {}
                for _ in range(256):
                    if nonlinear:
                        truth = tuple(tuple((a*x*x+b*x+c) % N for x in range(N))
                                      for a,b,c in [(rng.randrange(1,N),rng.randrange(N),
                                                      rng.randrange(N)) for _ in range(2)])
                    else:
                        truth = tuple(rng.choice(FAMILY) for _ in range(2))
                    keys = [rng.sample(range(N), support) for _ in range(2)]
                    candidates = [[law for law in FAMILY if all(law[k] == true[k] for k in ks)]
                                  for true,ks in zip(truth,keys,strict=True)]
                    laws = tuple(product(*candidates))
                    weights = (1.,)*len(laws)
                    chain = tuple(rng.randrange(2) for _ in range(16))
                    starts = rng.sample(range(N), 2)
                    for depth in (1,2,4,8,16):
                        for mode,fn in (("fixed",endpoint_distribution),
                                        ("resampled",resampled_distribution)):
                            key = (depth,mode)
                            s = scores.setdefault(key,{"n": 0,"correct": 0,"pair_correct": 0,
                                                           "accepted": 0,"wrong_accepted": 0,
                                                           "nll": 0.,"brier": 0.,"confidence": 0.})
                            pair = True
                            for start in starts:
                                y=start
                                for op in chain[:depth]:
                                    y=truth[op][y]
                                p=fn(laws,weights,start,chain[:depth])
                                pred=max(range(N),key=p.__getitem__)
                                correct=pred==y
                                pair &= correct
                                confidence=p[pred]
                                s["n"]+=1
                                s["correct"]+=correct
                                s["accepted"]+=confidence>=.9
                                s["wrong_accepted"]+=confidence>=.9 and not correct
                                s["confidence"]+=confidence
                                s["nll"]-=math.log(max(p[y],1e-12))
                                s["brier"]+=sum((v-(i==y))**2 for i,v in enumerate(p))
                            s["pair_correct"]+=pair
                for (depth,mode),s in scores.items():
                    for k in ("nll","brier","confidence"):
                        s[k]/=s["n"]
                    rows.append(dict(seed=seed,nonlinear=nonlinear,support=support,
                                     depth=depth,mode=mode,**s))
    return rows


if __name__=="__main__":
    rows=evaluate()
    Path(__file__).with_name("results.json").write_text(json.dumps(rows,indent=2)+"\n")
    for nonlinear,support in product((False,True),(1,2)):
        for mode in ("fixed","resampled"):
            subset=[r for r in rows if (r["nonlinear"],r["support"],r["depth"],r["mode"])
                    ==(nonlinear,support,16,mode)]
            print(nonlinear,support,mode, {k:round(sum(r[k] for r in subset)/len(subset),5)
                                          for k in ("correct","pair_correct","accepted","wrong_accepted","nll","brier")})
