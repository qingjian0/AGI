"""Controlled span reconstruction training on real CPython source bytes."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData
from experiments.continual_execution.run import (
    acquisition,
    encode,
    free_score,
    fresh,
    make_groups,
)
from experiments.longer_real_training.run import independent_code, loss
from experiments.unified_sequence.run import TASKS, evaluate

OUT = Path(__file__).parent


def pack_spans(raw, mode, rng):
    """Same source bytes; move target span last behind a visible task delimiter.

    For causal control, put the suffix *after* target so it is unobserved when
    reconstructing. Shuffle mode exposes its multiset but not original order.
    """
    rows = []
    masks = []
    for row in raw.tolist():
        start = rng.randrange(24, 65)
        width = 12
        prefix, span, suffix = row[:start], row[start:start+width], row[start+width:]
        scrambled = suffix[:]
        rng.shuffle(scrambled)
        if mode == "causal":
            sequence = prefix + [0] + span + suffix
            target_start = len(prefix)
        else:
            sequence = prefix + [0] + (suffix if mode == "ordered" else scrambled) + [1] + span
            target_start = len(sequence)-width-1
            # Causal control also has one extra trailing delimiter (equal length).
        if mode == "causal":
            sequence += [1]
        mask = [False]*(len(sequence)-1)
        mask[target_start:target_start+width] = [True]*width
        rows.append(sequence)
        masks.append(mask)
    seq = torch.tensor(rows)
    return seq[:,:-1], seq[:,1:], torch.tensor(masks)


@torch.no_grad()
def span_metrics(model, raw):
    out = {}
    for mode in ("causal", "ordered", "shuffle"):
        x,y,mask = pack_spans(raw,mode,random.Random(9137))
        logits = model(x)
        nll = F.cross_entropy(logits[mask], y[mask])
        correct = (logits[mask].argmax(-1)==y[mask]).reshape(-1,12)
        out[mode] = {"bpb": float(nll)/math.log(2), "bytes": int(correct.numel()),
                     "correct":int(correct.sum()),"whole":int(correct.all(-1).sum())}
    return out


def digest_batch(hasher, batch):
    for row in batch:
        hasher.update(row.numpy().tobytes())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=80)
    p.add_argument("--seeds",type=int,nargs="+",default=[1301,1303])
    args=p.parse_args()
    torch.set_num_threads(1)
    held={"same":make_groups(13001,8), "long":make_groups(13002,8,100,1000),
          "style":make_groups(13003,8,100,1000,style=1)}
    excluded={r[1] for gs in held.values() for g in gs for r in g}
    results=[]
    for seed in args.seeds:
        data=SequenceData(seed)
        training=make_groups(seed,48,forbidden=excluded)
        code, manifest=independent_code(data)
        old={t:data.batch(t,split="held",batch_size=24,rng=random.Random(13300+i))
             for i,t in enumerate(TASKS)}
        def assess(model, code=code, old=old):
            return {"code_bpb":float(loss(model, code).detach())/math.log(2),
                    "spans":span_metrics(model,code[0]),
                    "old_tasks":evaluate(model,old),
                    "free":{k:free_score(model,g) for k,g in held.items()}}
        warm=assess(fresh())
        for mode in ("causal","shuffle","ordered"):
            model=fresh()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
            rng=random.Random(seed+10)
            span_rng=random.Random(seed+20)
            rs={t:random.Random(seed*100+i) for i,t in enumerate(TASKS)}
            sha=hashlib.sha256()
            counts={"span":0,"new":0,**{t:0 for t in TASKS}}
            curve=[]
            for step in range(args.steps):
                g=rng.sample(training,2)
                batch=encode(g)
                digest_batch(sha,batch)
                replay={t:data.batch(t,batch_size=4 if t=="language" else 2,rng=rs[t])
                        for t in TASKS}
                for t,b in replay.items():
                    digest_batch(sha,b)
                    counts[t]+=int(b[-1].sum())
                aux=pack_spans(replay["language"][0],mode,span_rng)
                counts["span"]+=int(aux[-1].sum())
                counts["new"]+=int(batch[-1].sum())
                optimizer.zero_grad(set_to_none=True)
                nll,_=acquisition(model,batch)
                span_loss=loss(model,aux)
                total=nll+.3*loss(model,replay["language"])+.3*span_loss
                total+=.1*sum(loss(model,replay[t]) for t in TASKS[1:])
                assert torch.isfinite(total)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                if (step+1)%20==0:
                    curve.append([step+1,float(nll.detach()),float(span_loss.detach())])
            final=assess(model)
            weights=OUT/f"{seed}_{mode}.npz"
            np.savez_compressed(weights,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            r={"seed":seed,"mode":mode,"updates":args.steps,"targets":counts,
               "source_sha256":sha.hexdigest(),"warm":warm,"final":final,
               "curve":curve,"parameters":sum(x.numel() for x in model.parameters()),
               "weights_sha256":hashlib.sha256(weights.read_bytes()).hexdigest()}
            if mode!="causal":
                assert r["source_sha256"]==results[-1]["source_sha256"]
            results.append(r)
            (OUT/"results.json").write_text(json.dumps({"rows":results,"manifest":manifest,
                "source_manifest":data.manifest(),"base_sha256":hashlib.sha256(
                    (OUT.parent/"longer_real_training/809_constant.npz").read_bytes()).hexdigest(),
                "updates":sum(r["updates"] for r in results)},allow_nan=False,separators=(",",":"))+"\n")
            print(seed,mode,final["code_bpb"],final["spans"],
                  {k:(v["exact"],v["all_four"]) for k,v in final["free"].items()},flush=True)


if __name__=="__main__":
    main()
