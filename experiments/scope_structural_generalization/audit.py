"""Frozen, independently generated branch reentry and deep-history audit."""
import argparse
import gzip
import hashlib
import json
import random

import numpy as np
import torch

from agi_ai.causal_quad import Quad
from experiments.scope_structural_generalization.run import (
    DECLARE,
    HERE,
    LOCAL,
    POP,
    PUSH,
    READ,
    SEEDS,
    UP,
    FrameRouter,
    evaluate,
    exact,
    frozen,
    test_quads,
)


def stress(seed, depth, names, read_inner, count=32):
    rng = random.Random(seed)
    cases, tries = [], 0
    while len(cases) < count:
        tries += 1
        target = rng.sample(range(names), 2)
        noise = rng.sample([v for v in range(names) if v not in target], 2)
        events = [(DECLARE, v) for v in rng.sample(range(names), names)]
        # Two complete call/return cycles at novel depth, then a fresh
        # branch reuses the same frame slots. Writes propagate before pop.
        for _ in range(2):
            for _ in range(depth):
                events.append((PUSH, 0))
                declared = rng.sample(range(names), 2)
                events.extend((DECLARE, v) for v in declared)
                events.extend((LOCAL, rng.choice(declared)) for _ in range(2))
                events.append((UP, rng.randrange(names)))
            events.extend((POP, 0) for _ in range(depth))
        for _ in range(depth-1):
            events.append((PUSH, 0))
            declared = rng.sample(range(names), 2)
            events.extend((DECLARE, v) for v in declared)
            events.append((UP, rng.randrange(names)))
        events.append((PUSH, 0))
        events.extend((DECLARE, v) for v in target+noise)
        index = len(events)
        events.extend([(UP,target[0]),(LOCAL,target[1]),(LOCAL,noise[0]),(LOCAL,noise[1])])
        if not read_inner:
            events.append((POP, 0))
        events.extend([(READ,target[0]),(READ,target[1])])
        size = sum(k in (DECLARE,LOCAL,UP) for k,_ in events)
        alphabet = rng.sample("0123456789",4)
        values = []
        while len(values) < size:
            v = int(rng.choice([c for c in alphabet if c != "0"])+
                    "".join(rng.choices(alphabet,k=7)))
            if v not in values:
                values.append(v)
        rows, prompts = [], []
        for s,n in ((0,0),(1,0),(0,1),(1,1)):
            ev=list(events)
            vals=list(values)
            if s:
                ev[index]=(LOCAL,target[0])
                ev[index+1]=(UP,target[1])
            if n:
                vals[-2],vals[-1]=vals[-1],vals[-2]
            it=iter(vals)
            # Alphabetic codes leave decimal characters belonging only
            # to actual literal input, so novel-digit test covers prompt.
            prompts.append("\n".join(f"{chr(97+k)}:{chr(97+v)}:{next(it) if k in (DECLARE,LOCAL,UP) else ''}"
                                      for k,v in ev).encode())
            rows.append((ev,vals))
        pairs=[[vs[j] for j in exact(ev,vs)] for ev,vs in rows]
        ans=[str(a-b).encode()+b"\n" for a,b in pairs]
        if ans[0]==ans[1] or ans[0]!=ans[2] or ans[1]!=ans[3]:
            continue
        if not all((set(a)&set(b"0123456789"))-set(p) for a,p in zip(ans,prompts,strict=True)):
            continue
        cases.append((rows,Quad(tuple(prompts),tuple(ans)),pairs))
    return cases, tries


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--density-only", action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(1)
    cell,_=frozen()
    extra={(d,n,inner):stress(100829+d*100+n*3+inner,d,n,inner)
           for d,n in ((4,8),(12,16)) for inner in (False,True)}
    cases={(d,n):[q for seed in (99181,99191) for q in test_quads(seed,d,n)[0]]
           for d,n in ((1,4),(2,4),(4,8),(8,16))}
    outputs=[]
    for seed in SEEDS:
        suffix = "_density" if args.density_only else ""
        with gzip.open(HERE/f"results_{seed}{suffix}_evidence.json.gz","rt") as f:
            primary=json.load(f)
        for row in primary:
            arm=row["declared_state"]
            arm_name=arm if arm=="density" else int(arm)
            path=HERE/f"{seed}_{arm_name}.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row["weight_sha256"]
            model=FrameRouter(arm)
            with np.load(path) as w:
                model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            for (d,n),panel in cases.items():
                for hard in (False,True):
                    metrics,records=evaluate(model,cell,panel,d,n,hard)
                    saved=row["panels"][f"{d}/{n}/{int(hard)}"]
                    assert metrics==saved["metrics"] and records==saved["records"]
            print(seed,arm,"all primary outputs reloaded exactly",flush=True)
            for (d,n,inner),(panel,tries) in extra.items():
                for hard in (False,True):
                    metrics,records=evaluate(model,cell,panel,d,n,hard)
                    outputs.append({"seed":seed,"arm":arm,"depth":d,"names":n,"inner":inner,
                                    "hard":hard,"tries":tries,"quads":len(panel),"metrics":metrics,
                                    "records":records})
                    print(seed,arm,d,n,inner,hard,metrics,flush=True)
    data=(json.dumps(outputs,separators=(",",":"))+"\n").encode()
    (HERE/f"stress{suffix}_evidence.json.gz").write_bytes(gzip.compress(data,mtime=0))
    (HERE/f"stress{suffix}.json").write_text(json.dumps([{k:v for k,v in o.items() if k!="records"}
                                                 for o in outputs],indent=2)+"\n")


if __name__=="__main__":
    main()
