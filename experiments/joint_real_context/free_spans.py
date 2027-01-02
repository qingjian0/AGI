"""Fixed-width autoregressive rollout of held source gap, no target prefix."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.sequence_data import SequenceData
from experiments.continual_execution.run import fresh
from experiments.joint_real_context.run import pack_spans
from experiments.longer_real_training.run import independent_code

OUT=Path(__file__).parent


@torch.no_grad()
def score(model,raw,mode):
    x,y,mask=pack_spans(raw,mode,random.Random(9137))
    prompts=[bytes(x[i,:int(mask[i].nonzero()[0])+1].tolist()) for i in range(len(x))]
    targets=[bytes(y[i,mask[i]].tolist()) for i in range(len(x))]
    outputs=[b"" for _ in prompts]
    for _ in range(12):
        rows=[p+o for p,o in zip(prompts,outputs,strict=True)]
        t=torch.zeros(len(rows),max(map(len,rows)),dtype=torch.long)
        obs=torch.zeros_like(t,dtype=torch.bool)
        for i,row in enumerate(rows):
            t[i,:len(row)]=torch.tensor(list(row))
            obs[i,:len(row)]=True
        logits=model(t,mask=obs)
        pred=logits[torch.arange(len(rows)),obs.sum(1)-1].argmax(-1).tolist()
        outputs=[o+bytes([v]) for o,v in zip(outputs,pred,strict=True)]
    new=[(i,j) for i,(p,t) in enumerate(zip(prompts,targets,strict=True))
         for j,v in enumerate(t) if v not in p]
    return {"n":len(targets),"whole":sum(t==o for t,o in zip(targets,outputs,strict=True)),
            "correct":sum(a==b for t,o in zip(targets,outputs,strict=True)
                          for a,b in zip(t,o,strict=True)),
            "noncopy":len(new),"noncopy_correct":sum(targets[i][j]==outputs[i][j] for i,j in new),
            "cases":[{"prompt":p.hex(),"target":t.hex(),"output":o.hex()}
                     for p,t,o in zip(prompts,targets,outputs,strict=True)]}


def main():
    torch.set_num_threads(1)
    raw=independent_code(SequenceData(1301))[0][0]
    rows=[]
    for weight in [None,*sorted(OUT.glob("*.npz"))]:
        model=fresh().eval()
        if weight:
            with np.load(weight,allow_pickle=False) as w:
                model.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
        rows.append({"weights":weight.name if weight else "warm",
                     "panels":{m:score(model,raw,m) for m in ("causal","ordered")}})
    (OUT/"free_spans.json").write_text(json.dumps(rows,separators=(",",":"))+"\n")
    print([(r["weights"],{k:(v["correct"],v["whole"],v["noncopy_correct"],v["noncopy"])
             for k,v in r["panels"].items()}) for r in rows])


if __name__=="__main__":
    main()
