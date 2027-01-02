"""Frozen byte-model causal/nuisance intervention test using CPython semantics."""
import hashlib
import json
import keyword
import random
import string
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_quad import Quad, score
from agi_ai.independent_semantics import _greedy
from experiments.adaptive_cognition_training.run import new_model
from experiments.semantic_noncopy.run import NumericSequence

OUT = Path(__file__).parent
SEEDS = (1481,1483,1487)
FAMILIES = ("sub","square_add")
PANELS = ("short","renamed","overwritten")


def build(seed, family, panel, count=16):
    rng=random.Random(seed)
    rows=[]
    used=set()
    for _ in range(30000):
        names=(rng.sample(list(string.ascii_lowercase),4) if panel=="short"
               else ["".join(rng.sample(string.ascii_lowercase,3)) for _ in range(4)])
        if len(set(names))!=4 or any(keyword.iskeyword(name) for name in names):
            continue
        x,y,_u,_v=names
        values=rng.sample(range(11,100),4)
        order=rng.sample(range(4),4)
        stale=rng.sample(range(11,100),4) if panel=="overwritten" else []
        stale_code="".join(f"{names[i]} = {stale[i]}\n" for i in order) if stale else ""
        expression=f"{x}-{y}" if family=="sub" else f"{x}*{x}+{y}"
        prompts,answers=[],[]
        for c,n in ((False,False),(True,False),(False,True),(True,True)):
            vals=values.copy()
            if c:
                vals[0],vals[1]=vals[1],vals[0]
            if n:
                vals[2],vals[3]=vals[3],vals[2]
            assignments=stale_code+"".join(f"{names[i]} = {vals[i]}\n" for i in order)
            ns={}
            # Source exclusively constructed from random identifiers and integer literals.
            exec(compile(assignments,"<generated assignments>","exec"),{"__builtins__":{}},ns)  # noqa: S102
            result=eval(compile(expression,"<generated expression>","eval"),{"__builtins__":{}},ns)
            prompts.append((assignments+expression+" => ").encode())
            answers.append((str(result)+"\n").encode())
        if answers[0]==answers[1] or any(p in used for p in prompts):
            continue
        if not all((set(a)&set(b"0123456789"))-set(p) for p,a in zip(prompts,answers,strict=True)):
            continue
        q=Quad(tuple(prompts),tuple(answers))
        rows.append(q)
        used.update(prompts)
        if len(rows)==count:
            return rows
    raise RuntimeError(f"insufficient noncopy quadruples: {family}, {panel}, {len(rows)}")


@torch.no_grad()
def prob(model, prompts):
    lens=torch.tensor([len(p) for p in prompts])
    x=torch.zeros(len(prompts),int(lens.max()),dtype=torch.long)
    for i,p in enumerate(prompts):
        x[i,:len(p)]=torch.tensor(list(p))
    mask=torch.arange(x.shape[1])[None]<lens[:,None]
    return model(x,mask)[torch.arange(len(prompts)),lens-1].softmax(-1)


def diagnostic(model,q):
    shared=0
    while q.answers[0][shared]==q.answers[1][shared]:
        shared+=1
    # Identical target prefix for all four conditions, used ONLY for a
    # diagnostic at the first distinguishing byte. Never fed to free generation.
    prefix=q.answers[0][:shared]
    p=prob(model,[x+prefix for x in q.prompts])
    a,b=q.answers[0][shared],q.answers[1][shared]
    directed=((p[0,a]-p[0,b])-(p[1,a]-p[1,b])
              +(p[2,a]-p[2,b])-(p[3,a]-p[3,b]))/2
    def tv(i,j):
        return (p[i]-p[j]).abs().sum()/2
    return {"relevant_tv":float((tv(0,1)+tv(2,3))/2),
            "nuisance_tv":float((tv(0,2)+tv(1,3))/2),
            "directed":float(directed),
            "first_distinguishing_prefix_bytes":shared}


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    all_panels={(s,f,p):build(s,f,p) for s in SEEDS for f in FAMILIES for p in PANELS}
    models=[("delta32",new_model("delta32"),OUT.parent/"adaptive_cognition_training/delta32.npz"),
            ("copy31",new_model("copy31"),OUT.parent/"adaptive_cognition_training/copy31.npz"),
            ("long809",NumericSequence(),OUT.parent/"longer_real_training/809_constant.npz")]
    report={"training_updates":0,"seeds":SEEDS,"generation_cap":16,"rows":[]}
    for label,model,path in models:
        with np.load(path,allow_pickle=False) as w:
            model.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
        model.eval()
        for (seed,family,panel),quadruples in all_panels.items():
            prompts=[p for q in quadruples for p in q.prompts]
            outputs=[]
            for i in range(0,len(prompts),16):
                outputs.extend(_greedy(model,prompts[i:i+16],limit=16))
            records=[]
            for i,q in enumerate(quadruples):
                generated=outputs[i*4:i*4+4]
                records.append(dict(prompts=[p.hex() for p in q.prompts],
                                    references=[a.hex() for a in q.answers],
                                    outputs=[o.hex() for o in generated],
                                    **score(q,generated),**diagnostic(model,q)))
            report["rows"].append({"model": label,"weight_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                       "seed": seed,"family": family,"panel": panel,"records": records})
        print(label, sum(r["strict"] for x in report["rows"] if x["model"]==label for r in x["records"]),flush=True)
    (OUT/"results.json").write_text(json.dumps(report,separators=(",",":"))+"\n")
    for label,_,_ in models:
        for panel in PANELS:
            records=[r for x in report["rows"] if x["model"]==label and x["panel"]==panel
                     for r in x["records"]]
            aggregate={k:round(sum(r[k] for r in records)/len(records),5)
                       for k in ("relevant_tv","nuisance_tv","directed")}
            print(label,panel,len(records),sum(r["exact"] for r in records),
                  sum(r["strict"] for r in records),aggregate)
if __name__=="__main__":
    main()
