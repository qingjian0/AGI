"""Frozen-pair diagnosis: span boundary vs role choice, no training."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_quad import score
from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build
from experiments.scope_raw_binding_learning.run import (
    BATCH,
    CAP,
    TRAIN_SEEDS,
    SourceRouter,
    arithmetic_prompt,
    encode,
    frozen,
)

OUT = Path(__file__).parent


def literal(prompt, begin, end, snap):
    if not 0 <= begin <= end < len(prompt):
        return None
    if not prompt[begin:end+1].isdigit():
        return None
    if snap:
        # Explicit byte-class boundary, no reference position or role labels.
        while begin > 0 and 48 <= prompt[begin-1] <= 57:
            begin -= 1
        while end+1 < len(prompt) and 48 <= prompt[end+1] <= 57:
            end += 1
    value = prompt[begin:end+1]
    if len(value)>64 or (len(value)>1 and value[0]==48):
        return None
    return value


def pairs_for(p, idx, gold):
    left,right = (literal(p,*idx[:2],False),literal(p,*idx[2:],False))
    l_snap,r_snap = (literal(p,*idx[:2],True),literal(p,*idx[2:],True))
    a,b = (str(gold[0]).encode(),str(gold[1]).encode())
    return {"raw": (left,right), "snap": (l_snap,r_snap),
            "oracle_left": (a,right), "oracle_right": (left,b), "oracle_both": (a,b),
            "left_correct": left==a, "right_correct": right==b,
            "left_snap_correct": l_snap==a,"right_snap_correct": r_snap==b}


def arg_pairs(pair):
    return pair if pair[0] is not None and pair[1] is not None else None


def main():
    torch.set_num_threads(1)
    cases = [c for f in FAMILIES for s in SEEDS for c in build(s,f)]
    prompts = [p for c in cases for p in c.quad.prompts]
    gold = [x for c in cases for x in c.operands]
    root=OUT.parent/"scope_raw_binding_learning"
    arith=frozen()
    rows=[]
    for seed in TRAIN_SEEDS:
        prior=json.loads((root/f"results_{seed}.json").read_text())
        for content in (False,True):
            model=SourceRouter(content)
            path=root/f"{seed}_{int(content)}.npz"
            with np.load(path) as w:
                model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            model.eval()
            indices=[]
            with torch.no_grad():
                for i in range(0,len(prompts),BATCH):
                    x,mask=encode(prompts[i:i+BATCH])
                    indices.extend(model(x,mask).argmax(-1).tolist())
            detail=[pairs_for(p,idx,t) for p,idx,t in zip(prompts,indices,gold,strict=True)]
            archived=next(r for r in prior if r["content_attention"]==content)
            metrics={}
            all_outputs={}
            for arm in ("raw","snap","oracle_left","oracle_right","oracle_both"):
                predictions=[arg_pairs(d[arm]) for d in detail]
                outputs=arith.generate([arithmetic_prompt(p) for p in predictions],limit=CAP)
                assert len(outputs)==len(prompts)
                panel={}
                for f in FAMILIES:
                    ids=[i for i,c in enumerate(cases) if c.family==f]
                    per=[score(cases[i].quad,outputs[4*i:4*i+4],max_bytes=CAP) for i in ids]
                    panel[f]={"n":4*len(ids),"quads":len(ids),"exact":sum(x["exact"] for x in per),
                              "strict":sum(x["strict"] for x in per),
                              "pair_exact":sum(predictions[j] is not None
                                               and tuple(map(int,predictions[j]))==gold[j]
                                               for i in ids for j in range(4*i,4*i+4))}
                    if arm=="raw":
                        expected=[o for r in archived["panels"][f]["records"] for o in r["outputs"]]
                        assert expected==[outputs[j].decode() for i in ids for j in range(4*i,4*i+4)]
                metrics[arm]=panel
                all_outputs[arm]=[o.decode() for o in outputs]
            rows.append({"seed":seed,"content":content,
                         "weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                         "left_exact":sum(d["left_correct"] for d in detail),
                         "right_exact":sum(d["right_correct"] for d in detail),
                         "left_snap_exact":sum(d["left_snap_correct"] for d in detail),
                         "right_snap_exact":sum(d["right_snap_correct"] for d in detail),
                         "rows":metrics,"indices":indices,"outputs":all_outputs})
            print(seed,content,{a:(sum(p["exact"] for p in fs.values()),
                                  sum(p["strict"] for p in fs.values()))
                                for a,fs in metrics.items()},flush=True)
    evidence=gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    (OUT/"evidence.json.gz").write_bytes(evidence)
    summary={"cases":len(cases),"unique_prompts":len(prompts),"actual_model_calls":len(prompts)*len(rows)*5,
             "evidence_sha256":hashlib.sha256(evidence).hexdigest(),
             "rows":[{k:v for k,v in r.items() if k not in ("indices","outputs")} for r in rows]}
    (OUT/"results.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
