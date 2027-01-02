"""Matched continual acquisition with answer-distribution consistency across equivalent calls."""
import argparse
import hashlib
import inspect
import json
import math
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_data import SequenceData
from experiments.longer_real_training.run import (
    checkpoint_metrics,
    independent_code,
    loss,
    new_model,
    prior_prompts,
)
from experiments.semantic_noncopy.run import TRAIN, panel
from experiments.unified_sequence.run import TASKS

OUT = Path(__file__).parent
BASE = OUT.parent / "longer_real_training/809_constant.npz"
OPS = {"gcd": math.gcd, "lcm": math.lcm}


def prompt(name, a, b, style=0):
    doc = inspect.getdoc(OPS[name]).splitlines()[0]
    sep = "," if not style else " , "
    return f"{doc}\nmath.{name}({a}{sep}{b}) => ".encode()


def make_groups(seed, n, lo=12, hi=100, style=0, forbidden=()):
    """Each group is two different calls and their equivalent swapped forms."""
    rng = random.Random(seed)
    seen = set(forbidden)
    groups = []
    while len(groups) < n:
        name = rng.choice(tuple(OPS))
        a, b = rng.randrange(lo, hi), rng.randrange(lo, hi)
        digits = str(a)
        c = int(digits[1] + digits[0] + digits[2:])
        if len(str(c)) != len(digits) or len({a,b,c}) != 3:
            continue
        vals = [(a,b),(b,a),(c,b),(b,c)]
        ps = [prompt(name,u,v,style) for u,v in vals]
        ys = [f"{OPS[name](u,v)}\n".encode() for u,v in vals]
        if ys[0] == ys[2] or any(p in seen for p in ps):
            continue
        if any(not (set(y) & set(b"0123456789") - set(p)) for p,y in zip(ps,ys,strict=True)):
            continue
        assert Counter(ps[0]) == Counter(ps[2])
        assert Counter(ps[1]) == Counter(ps[3])
        seen.update(ps)
        groups.append([(name,p,y,u,v) for p,y,(u,v) in zip(ps,ys,vals,strict=True)])
    return groups


def encode(groups):
    rows = [r for g in groups for r in g]
    width = max(len(p)+len(y)-1 for _,p,y,_,_ in rows)
    x = torch.zeros(len(rows),width,dtype=torch.long)
    y = torch.zeros_like(x)
    obs = torch.zeros_like(x,dtype=torch.bool)
    target = torch.zeros_like(obs)
    for i,(_,p,a,_,_) in enumerate(rows):
        s = p+a
        x[i,:len(s)-1] = torch.tensor(list(s[:-1]))
        y[i,:len(s)-1] = torch.tensor(list(s[1:]))
        obs[i,:len(s)-1] = True
        target[i,len(p)-1:len(s)-1] = True
    return x,y,obs,target


def acquisition(model, batch):
    x,y,obs,target = batch
    logits = model(x,mask=obs)
    nll = F.cross_entropy(logits[target],y[target])
    divergence = []
    for i in range(0,len(x),2):
        a,b = (logits[j,target[j]].log_softmax(-1) for j in (i,i+1))
        # Symmetric, both sides learn; equal true answer prefixes at each position.
        assert a.shape == b.shape
        divergence.append(.5*((a.exp()*(a-b)).sum(-1).mean() +
                                 (b.exp()*(b-a)).sum(-1).mean()))
    return nll, torch.stack(divergence).mean()


@torch.no_grad()
def free_score(model, groups):
    predictions, records, total, count = [], [], 0.,0
    rows = [r for g in groups for r in g]
    model.eval()
    for k in range(0,len(groups),4):
        gs = groups[k:k+4]
        batch = encode(gs)
        l,_ = acquisition(model,batch)
        n = int(batch[-1].sum())
        total += float(l)*n
        count += n
        predictions.extend(_greedy(model,[r[1] for g in gs for r in g],limit=14))
    good = []
    for (name,p,y,a,b),guess in zip(rows,predictions,strict=True):
        good.append(y==guess)
        records.append({"operation":name,"prompt":p.decode(),"answer":y.decode(),
                        "generated":guess.hex()})
    model.train()
    return {"n":len(rows),"exact":sum(good),"all_four":sum(
        all(good[i:i+4]) for i in range(0,len(good),4)),
        "swap_both":sum(a and b for a,b in zip(good[::2],good[1::2],strict=True)),
        "swap_agreement":sum(a==b for a,b in zip(predictions[::2],predictions[1::2],strict=True)),
        "bpb":total/count/math.log(2),"records":records}


def fresh():
    m = new_model()
    with np.load(BASE,allow_pickle=False) as w:
        m.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--seeds",type=int,nargs="+",default=[1161,1171])
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    held = {"same":make_groups(12100,12), "long":make_groups(12101,12,100,1000),
            "format":make_groups(12102,12,100,1000,style=1)}
    excluded = {r[1] for gs in held.values() for g in gs for r in g}
    # Original held prompts from the earlier numeric study are never sampled
    # as training examples in this round.
    old = {name:panel(name,random.Random(333),12) for name in TRAIN}
    prior = prior_prompts()
    assert all(r.prompt() in prior for rows in old.values() for r in rows)
    results=[]
    for seed in args.seeds:
        data=SequenceData(seed)
        training=make_groups(seed,72,forbidden=excluded)
        assert not excluded.intersection(r[1] for g in training for r in g)
        old_batches={t:data.batch(t,split="held",batch_size=24,rng=random.Random(12400+i))
                     for i,t in enumerate(TASKS)}
        code,manifest=independent_code(data)
        def assess(m, old_batches=old_batches, code=code):
            d=checkpoint_metrics(m,old,old_batches,code)
            return {"old_numeric":d["numeric"],"old_tasks":d["old_tasks"],
                    "code_bpb":d["independent_code_bpb"],
                    "new":{k:free_score(m,g) for k,g in held.items()}}
        warm=assess(fresh())
        for arm in ("nll","consistency"):
            model=fresh()
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            rng=random.Random(seed+4000)
            rs={t:random.Random(seed*100+i) for i,t in enumerate(TASKS)}
            digest=hashlib.sha256()
            counts={t:0 for t in ("new",*TASKS)}
            curve=[]
            start=perf_counter()
            for step in range(args.steps):
                gs=rng.sample(training,2)
                batch=encode(gs)
                for g in gs:
                    for _,p,y,_,_ in g:
                        digest.update(p+b"\0"+y)
                counts["new"]+=int(batch[-1].sum())
                replay={t:data.batch(t,batch_size=4 if t=="language" else 2,rng=rs[t])
                        for t in TASKS}
                for t,b in replay.items():
                    counts[t]+=int(b[-1].sum())
                    for v in b:
                        digest.update(v.numpy().tobytes())
                opt.zero_grad(set_to_none=True)
                nll,agree=acquisition(model,batch)
                total=(nll+(.5 if arm=="consistency" else 0)*agree
                       +.4*loss(model,replay["language"])
                       +.1*sum(loss(model,replay[t]) for t in TASKS[1:]))
                assert torch.isfinite(total)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if (step+1)%25==0:
                    curve.append([step+1,float(nll.detach()),float(agree.detach())])
            final=assess(model)
            weights=args.out/f"{seed}_{arm}.npz"
            np.savez_compressed(weights,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            r={"seed":seed,"arm":arm,"updates":args.steps,"training_examples":8*args.steps,
               "targets":counts,"training_sha256":digest.hexdigest(),"warm":warm,"final":final,
               "curve":curve,"seconds":perf_counter()-start,
               "parameters":sum(v.numel() for v in model.parameters()),
               "weights":weights.name,"weights_sha256":hashlib.sha256(weights.read_bytes()).hexdigest()}
            if arm=="consistency":
                assert results[-1]["training_sha256"]==r["training_sha256"]
            results.append(r)
            (args.out/"results.json").write_text(json.dumps({"rows":results,
                "updates":sum(x["updates"] for x in results),"base_sha256":hashlib.sha256(
                    BASE.read_bytes()).hexdigest(),"independent_code":manifest,
                "data_manifest":data.manifest(),"generation_limit":14},indent=2,allow_nan=False)+"\n")
            print(seed,arm,r["seconds"],"code",final["code_bpb"],"new",{
                k:(v["exact"],v["all_four"],v["swap_agreement"],v["bpb"])
                for k,v in final["new"].items()},flush=True)


if __name__=="__main__":
    main()
