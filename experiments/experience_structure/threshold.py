"""Unsupervised surprise threshold diagnostic, not a neural answer decoder."""
import json
import random

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData

from .run import BATCH, OUT, SEEDS, STEPS, EventSequence, counterfactual, episode, packed


@torch.no_grad()
def scores(model, rows):
    out=[]
    for i in range(0,len(rows),32):
        batch=rows[i:i+32]
        x,y,valid,_=packed(batch)
        logits=model(x,valid)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
        out.extend(np.asarray(loss[j,:len(p)-2].tolist()) for j,(p,_,_) in enumerate(batch))
    return out


def threshold(values):
    """Two-cluster one-dimensional squared-error fit without event labels."""
    lo,hi=np.quantile(values,[.1,.9])
    for _ in range(100):
        split=(lo+hi)/2
        a,b=values[values<=split],values[values>split]
        if not len(a) or not len(b):
            break
        x,y=a.mean(),b.mean()
        if max(abs(x-lo),abs(y-hi))<1e-7:
            break
        lo,hi=x,y
    return float((lo+hi)/2)


def evaluate(rows, data, split):
    correct=[]
    tp=fp=fn=0
    for (p,a,b),v in zip(rows,data,strict=True):
        detected=set(np.flatnonzero(v>split)+1)
        actual=set(b)
        tp+=len(detected & actual)
        fp+=len(detected - actual)
        fn+=len(actual - detected)
        # Explicit structural counting is an evaluator, not model inference.
        inferred=f"{1+len(detected)}/{len(p)-1-max(detected,default=0)}\n".encode()
        correct.append(inferred==a)
    return {"n":len(rows),"correct":sum(correct),"f1":2*tp/(2*tp+fp+fn),
            "tp":tp,"fp":fp,"fn":fn,"correct_vector":correct}


def main():
    torch.set_num_threads(1)
    result=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        data=SequenceData(seed,context=64)
        observed=[]
        for _ in range(STEPS):
            observed.extend(episode(rng) for _ in range(BATCH))
            data.batch("language",batch_size=4,rng=rng)
        held_rng=random.Random(seed+100000)
        panels={mode:[episode(held_rng,mode) for _ in range(128)]
                for mode in ("train","long","many","overlap")}
        originals=[episode(held_rng) for _ in range(64)]
        panels["paired"]=[row for original in originals for row in (original,counterfactual(original))]
        for content in (False,True):
            model=EventSequence(content=content)
            with np.load(OUT/f"{seed}_{'content' if content else 'clock'}.npz",
                         allow_pickle=False) as w:
                model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            model.eval()
            # All training prompts, held events excluded and labels never read
            # for fitting. Frozen model was supervised on event count/length.
            values=np.concatenate(scores(model,observed))
            split=threshold(values)
            results={name:evaluate(rows,scores(model,rows),split) for name,rows in panels.items()}
            pair=results["paired"]["correct_vector"]
            results["paired"]["both_correct"]=sum(a and b for a,b in zip(
                pair[::2],pair[1::2],strict=True))
            result.append({"seed":seed,"content":content,"threshold":split,
                           "train_unlabeled_positions":len(values),"results":results})
            print(seed,content,split,{k:(v["correct"],round(v["f1"],3))
                  for k,v in results.items()},results["paired"]["both_correct"],flush=True)
    (OUT/"threshold.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
