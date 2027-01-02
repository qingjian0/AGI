"""Combine frozen learned prefix, call, frame and arithmetic modules."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_quad import Quad, score
from experiments.learned_frame_boundary.run import Gate, canonical, transform
from experiments.scope_acceptance.fixtures import FAMILIES, build
from experiments.scope_factorized_memory.run import FactorizedNet, batch, frozen
from experiments.scope_learned_chain.run import diagnostics, flat, result_pair
from experiments.scope_structural_generalization.run import FrameRouter

OUT=Path(__file__).parent
STYLES=("2","7","tabs","variable")
HELD=(19871,19873)


def load(model,path):
    with np.load(path) as w:
        model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    return model.eval()


def data():
    base=[c for f in FAMILIES for s in HELD for c in build(s,f,8)]
    result={}
    for style in STYLES:
        cases=[]
        for c in base:
            q=Quad(tuple(transform(p,style) for p in c.quad.prompts),c.quad.answers)
            for p,a in zip(q.prompts,q.answers,strict=True):
                ns={"__builtins__":{}}
                # Only fixed generated, validated fixture and whitespace transform.
                exec(compile(p,"<generated-joint-event>","exec"),ns,ns)  # noqa: S102
                assert (str(ns["result"])+"\n").encode()==a
            cases.append((q,c.operands))
        result[style]=cases
    return result


@torch.no_grad()
def evaluate(cases,gate,lex,frame,arith,mode):
    prompts=[p for q,_ in cases for p in q.prompts]
    gold=[x for _,ps in cases for x in ps]
    normalized=[p if mode=="original" else canonical(p,gate) for p in prompts]
    results=[]; error={}
    for i in range(0,len(prompts),32):
        pp=normalized[i:i+32]
        x,mask,_,words=batch(pp)
        roles,key=lex(x,mask)
        packets,errs=diagnostics(pp,words,roles,key,tail_call=(mode in ("original","oracle_old")))
        for k,v in errs.items():
            error[k]=error.get(k,0)+v
        for packet in packets:
            try:
                pair=None if packet is None else result_pair(packet,frame,True)
            except (AssertionError,StopIteration,KeyError,IndexError):
                pair=None
            results.append(pair)
    outs=arith.generate([flat(p) for p in results],limit=16)
    ss=[score(q,outs[4*i:4*i+4]) for i,(q,_) in enumerate(cases)]
    return {"n":len(prompts),"quads":len(cases),
            "exact":sum(x["exact"] for x in ss),"strict":sum(x["strict"] for x in ss),
            "pair_exact":sum(a==b for a,b in zip(results,gold,strict=True)),
            "error":error,"outputs":[o.decode() for o in outs],"pairs":results}


def main():
    torch.set_num_threads(1)
    cases=data()
    arith=frozen()
    rows=[]
    for seed in (1823,1831):
        root=OUT.parent
        gate=load(Gate(True),root/"learned_frame_boundary"/f"{seed}_1.npz")
        old=load(FactorizedNet(),root/"scope_factorized_memory"/f"wrapper_{seed}.npz")
        role=load(FactorizedNet(),root/"learned_call_event"/f"{seed}_1.npz")
        frame=load(FrameRouter(True),root/"scope_structural_generalization"/f"{seed}_1.npz")
        result={}
        arms=(("original",None,old),("oracle_old",None,old),
              ("oracle_new",None,role),("joint_learned",gate,role),("missing_call",gate,old))
        for style,worlds in cases.items():
            result[style]={}
            for name,g,l in arms:
                result[style][name]=evaluate(worlds,g,l,frame,arith,name)
            print(seed,style,{a:(r["exact"],r["strict"]) for a,r in result[style].items()},flush=True)
        rows.append({"seed":seed,"panels":result})
    raw=gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    (OUT/"evidence.json.gz").write_bytes(raw)
    for row in rows:
        for panel in row["panels"].values():
            for arm in panel.values():
                arm.pop("outputs");arm.pop("pairs")
    (OUT/"results.json").write_text(json.dumps({"seed_data":HELD,"rows":rows,
        "evidence_sha256":hashlib.sha256(raw).hexdigest()},indent=2)+"\n")


if __name__=="__main__":
    main()
