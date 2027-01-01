"""Use real allowlisted CPython behavior outcomes for correction feedback."""
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.behavior_learning import (
    HELD,
    TRAIN,
    evaluation_panel,
    prompt,
    source_manifest,
    training_batch,
)
from agi_ai.causal_session import consume, generate
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from agi_ai.verified_retry import retry_prompt, targets

OUT=Path(__file__).parent
ROOT=OUT.parent
WEIGHT=ROOT/"behavior_learning"/"contrast"/"contrastive.npz"
STEPS=60
SEEDS=(353,359)
MODES=("direct","retry_unchecked","retry_verified")


def load():
    model=UnifiedSequence(width=32,memory=True)
    with np.load(WEIGHT,allow_pickle=False) as z:
        model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return model


@torch.no_grad()
def free(model, prompts):
    result=[]
    for i in range(0,len(prompts),16):
        s=consume(model,prompts[i:i+16])
        out,_=generate(model,s,max_bytes=24)
        result.extend(out)
    return result


def nll(model, prompts, answers):
    x,y,v,t=targets(prompts,answers)
    return F.cross_entropy(model(x,mask=v)[t],y[t])


@torch.no_grad()
def evaluate(model, pairs, code):
    model.eval()
    cases=[r for f in pairs for p in pairs[f] for r in p]
    prompts=[prompt(c,s) for c,s in cases]
    answers=[c.answer for c,_ in cases]
    first=free(model,prompts)
    # Both retry variants use the same actual first output; neither sees the answer.
    correct=[a==b for a,b in zip(first,answers,strict=True)]
    variants={"first":first}
    for mode in ("unchecked","verified"):
        retry=[retry_prompt(p,g,verdict if mode=="verified" else None)
               for p,g,verdict in zip(prompts,first,correct,strict=True)]
        second=free(model,retry)
        variants[mode+"_blind_retry"]=second
        # External verifier chooses to retain genuinely correct outputs
        # equally in both controls. Count actual repaired wrong cases separately.
        variants[mode+"_gated_retry"]=[a if ok else b for a,b,ok in zip(first,second,correct,strict=True)]
    metrics={}
    for mode,outs in variants.items():
        hit=[a==b for a,b in zip(outs,answers,strict=True)]
        metrics[mode]={"n":len(hit),"exact":sum(hit),
                       "paired":sum(a and b for a,b in zip(hit[::2],hit[1::2],strict=True)),
                       "wrong_to_right":sum(h and not old for h,old in zip(hit,correct,strict=True)),
                       "right_to_wrong":sum(old and not h for h,old in zip(hit,correct,strict=True))}
    x,y,m=code
    metrics["held_code_bpb"]=float(F.cross_entropy(model(x)[m],y[m]))/math.log(2)
    metrics["first_attempts_sha256"]=hashlib.sha256(b"\0".join(first)).hexdigest()
    return metrics


def main():
    torch.set_num_threads(1)
    frozen=load().eval()
    eval_seen,forbidden1=evaluation_panel(TRAIN,8301,4)
    eval_held,forbidden2=evaluation_panel(HELD,8303,8)
    forbidden=forbidden1|forbidden2
    rows=[]
    for seed in SEEDS:
        rng=random.Random(seed+111)
        data=SequenceData(seed)
        code_rng=random.Random(seed+222)
        raw_batches=[]
        for _ in range(STEPS):
            cases=training_batch(rng,8,forbidden)
            p=[prompt(c,s) for c,s in cases]
            a=[c.answer for c,_ in cases]
            raw_batches.append((p,a,data.batch("language",batch_size=4,rng=code_rng)))
        guesses=free(frozen,[p for ps,_,_ in raw_batches for p in ps])
        batches=[]
        for i,(p,a,c) in enumerate(raw_batches):
            g=guesses[i*8:i*8+8]
            batches.append((p,a,g,c))
        assert len(guesses)==STEPS*8
        code=data.batch("language",split="held",batch_size=32,rng=random.Random(seed+333))
        initial={"seen":evaluate(frozen,eval_seen,code),"held":evaluate(frozen,eval_held,code)}
        for mode in MODES:
            model=load()
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            start=perf_counter()
            for p,a,g,(x,y,m) in batches:
                model.train()
                ps = (p if mode=="direct" else
                      [retry_prompt(q,attempt,attempt==ans if mode=="retry_verified" else None)
                       for q,attempt,ans in zip(p,g,a,strict=True)])
                opt.zero_grad(set_to_none=True)
                loss=(nll(model,ps,a)+F.cross_entropy(model(x)[m],y[m]))/2
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            elapsed=perf_counter()-start
            row={"seed":seed,"mode":mode,"updates":STEPS,
                 "trained_answer_bytes":sum(len(a) for _,ans,_,_ in batches for a in ans),
                 "trained_code_bytes":STEPS*4*128,"training_attempts_correct":sum(a==g for _,ans,gs,_ in batches for a,g in zip(ans,gs,strict=True)),
                 "initial":initial,"seen":evaluate(model,eval_seen,code),"held":evaluate(model,eval_held,code),
                 "training_seconds":elapsed}
            if seed==SEEDS[0]:
                path=OUT/(mode+".npz")
                np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
                with np.load(path,allow_pickle=False) as z:
                    other=load()
                    other.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
                assert all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items())
                row["weight_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(row)
            print(seed,mode,row["training_attempts_correct"],row["held"],flush=True)
            report={"rows":rows,"actual_updates":sum(r["updates"] for r in rows),
                    "initial_sha256":hashlib.sha256(WEIGHT.read_bytes()).hexdigest(),
                    "source_manifest":source_manifest(),"language_manifest":data.manifest(),
                    "scope":"paired data seeds, shared inherited model, true offline verifier; input compute differs"}
            (OUT/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
