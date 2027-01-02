"""Diagnose whether prequential surprise exposes boundaries better than the gate."""
import json
import random

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData

from .run import (
    BATCH,
    OUT,
    SEEDS,
    STEPS,
    EventSequence,
    counterfactual,
    episode,
    packed,
)


def auc(scores, labels):
    scores,labels=np.asarray(scores),np.asarray(labels,dtype=bool)
    pos,neg=scores[labels],np.sort(scores[~labels])
    return float((np.searchsorted(neg,pos,"left")+np.searchsorted(neg,pos,"right")).sum()
                 / (2*len(neg)*len(pos)))


@torch.no_grad()
def audit(model, rows):
    labels=[]
    surprise=[]
    entropy=[]
    gate=[]
    for i in range(0,len(rows),32):
        chunk=rows[i:i+32]
        x,y,valid,_=packed(chunk)
        logits,g=model(x,valid,diagnostic=True)
        logp=logits.log_softmax(-1)
        loss=F.cross_entropy(logits.flatten(0,1), y.flatten(),reduction="none").reshape_as(y)
        ent=-(logp*logp.exp()).sum(-1)
        for j,(p,_,boundaries) in enumerate(chunk):
            for pos in range(1,len(p)-1):
                labels.append(pos in boundaries)
                # Prediction of already-observed byte uses only earlier bytes.
                surprise.append(float(loss[j,pos-1]))
                entropy.append(float(ent[j,pos-1]))
                gate.append(float(g[j,pos]))
    return {"surprise_auc":auc(surprise,labels),"prior_entropy_auc":auc(entropy,labels),
            "gate_auc":auc(gate,labels),"n_positions":len(labels)}


def main():
    torch.set_num_threads(1)
    result=[]
    for seed in SEEDS:
        # Reconstruct all exact exposed raw prompts and independent held panels.
        rng=random.Random(seed)
        data=SequenceData(seed,context=64)
        seen=[]
        for _ in range(STEPS):
            seen.extend(p for p,_,_ in [episode(rng) for _ in range(BATCH)])
            data.batch("language",batch_size=4,rng=rng)
        held_rng=random.Random(seed+100000)
        panels={mode:[episode(held_rng,mode) for _ in range(128)]
                for mode in ("train","long","many","overlap")}
        originals=[episode(held_rng) for _ in range(64)]
        panels["paired"]=[row for original in originals for row in (original,counterfactual(original))]
        overlap={name:len(set(seen).intersection(p for p,_,_ in rows))
                 for name,rows in panels.items()}
        unique={name:len({p for p,_,_ in rows}) for name,rows in panels.items()}
        for content in (False,True):
            model=EventSequence(content=content)
            path=OUT/f"{seed}_{'content' if content else 'clock'}.npz"
            with np.load(path,allow_pickle=False) as w:
                model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            model.eval()
            scores={name:audit(model, rows) for name,rows in panels.items()}
            result.append({"seed":seed,"content":content,"train_unique":len(set(seen)),
                           "held_prompt_overlap":overlap,"held_prompt_unique":unique,
                           "scores":scores})
            print(seed,content,overlap,{n:round(v["surprise_auc"],3) for n,v in scores.items()},
                  flush=True)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
