"""Independent held control topology and frozen weight replay."""
import gzip
import hashlib
import json

import numpy as np
import torch

from agi_ai.causal_quad import Quad
from experiments.learned_query_stop.run import (
    BRANCH,
    CALL,
    OUT,
    QUERY,
    SEEDS,
    TAIL,
    Controller,
    build,
    evaluate,
    frozen,
    simulate,
)


def early_cases(seed,depth,count=24):
    rows=[]
    for q,code,flags in build(seed,depth,count):
        pairs=[x for op,x in code if op==QUERY]
        branch=4*depth
        decoy=branch+3
        mid=depth//2
        new=[]
        for i in range(depth):
            new += [(BRANCH,4*i+3 if i==mid else 4*i+1),
                    (CALL,decoy+2*i),
                    (TAIL,4*(i+1) if i+1<depth else branch),
                    (QUERY,pairs[1])]
        new += [(BRANCH,branch+2),(QUERY,pairs[0]),(QUERY,pairs[1])]
        for i in range(depth):
            new += [(CALL,decoy+2*i+2) if i+1<depth else (BRANCH,decoy+2*i+1),
                    (QUERY,pairs[i+2])]
        name="f"+"abcdefghijklmnopqrstuvwxyz"[mid//26]+"abcdefghijklmnopqrstuvwxyz"[mid%26]
        marker=f"def {name}():\n".encode()
        extra=f"    if flag:\n        return {pairs[1][0]} - {pairs[1][1]}\n".encode()
        prompts=tuple(p.replace(marker,marker+extra) for p in q.prompts)
        for p,flag,y in zip(prompts,flags,q.answers,strict=True):
            ns={"__builtins__":{}}
            # Generated source, with fixed additional early branch only.
            exec(compile(p,"<generated-early>","exec"),ns,ns)  # noqa: S102
            a,b=simulate(new,flag)[0]
            assert y==str(a-b).encode()+b"\n"==str(ns["result"]).encode()+b"\n"
        rows.append((Quad(prompts,q.answers),new,flags))
    return rows


def main():
    torch.set_num_threads(1)
    old={str(d):[c for s in (19301,19303,19309) for c in build(s,d)]
          for d in (1,4,8,16)}
    held={str(d):[c for s in (19921,19927,19933) for c in early_cases(s,d)]
          for d in (3,12)}
    with gzip.open(OUT/"evidence.json.gz","rt") as f:
        data=json.load(f)
    cell=frozen()
    rows=[]
    for seed in SEEDS:
        for mode in ("nostack","noflag","full"):
            m=Controller(mode)
            path=OUT/f"{seed}_{mode}.npz"
            with np.load(path) as w:
                m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            m.eval()
            oldrow=next(r for r in data["rows"] if r["seed"]==seed and r["mode"]==mode)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==oldrow["weight_sha"]
            for d,cases in old.items():
                got=evaluate(m,cell,cases)
                expected=oldrow["panels"][d]
                assert got["outputs"]==expected["outputs"]
            panels={d:evaluate(m,cell,cases) for d,cases in held.items()}
            rows.append({"seed":seed,"mode":mode,"panels":panels})
            print(seed,mode,[(d,v["exact"],v["strict"]) for d,v in panels.items()],flush=True)
    ev=gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    (OUT/"early_evidence.json.gz").write_bytes(ev)
    for row in rows:
        for panel in row["panels"].values():
            panel.pop("outputs")
            panel.pop("pairs")
    (OUT/"early.json").write_text(json.dumps({"replay_exact":True,"rows":rows,
        "evidence_sha256":hashlib.sha256(ev).hexdigest()},indent=2)+"\n")


if __name__=="__main__":
    main()
