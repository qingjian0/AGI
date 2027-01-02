"""Continual adaptation: frozen shared state with learned vs input-independent residual routing.

The only learned gate input is the causal shared hidden state. No task-ID, parser,
role map, or reference output enters the inference graph. No promotion implied.
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.causal_quad import score
from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_data import SequenceData
from experiments.causal_dependency.run import build, diagnostic
from experiments.continual_execution.run import fresh
from experiments.longer_real_training.run import independent_code, loss
from experiments.unified_sequence.run import TASKS, evaluate

OUT = Path(__file__).parent
BASE = OUT.parent / "longer_real_training/809_constant.npz"


class ResidualState(nn.Module):
    """Frozen byte backbone, residual GRU, learned per-position routing.

    Both arms have identical trainable tensors and recurrence. The static arm
    sees a fixed vector at the gate; the dynamic arm sees the same causal
    state that enters the residual GRU. Bounded logit correction controls drift.
    """
    def __init__(self, dynamic):
        super().__init__()
        self.base = fresh()
        self.base.requires_grad_(False)
        self.dynamic = dynamic
        self.residual = nn.GRU(32, 32, batch_first=True)
        self.delta = nn.Linear(32, 256)
        self.gate = nn.Linear(32, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, ids, mask=None):
        if mask is None:
            mask = torch.ones_like(ids, dtype=torch.bool)
        # Exactly the backbone's stable compaction for arbitrary valid masks.
        pos = (mask.long().cumsum(1)-1).clamp_min(0)
        rows, cols = mask.nonzero(as_tuple=True)
        packed = torch.zeros_like(ids)
        packed[rows, pos[rows, cols]] = ids[rows, cols]
        valid = torch.arange(ids.shape[1], device=ids.device)[None] < mask.sum(1, keepdim=True)
        c = self.base.core
        with torch.no_grad():
            x, _ = c.recurrent(c.embedding(packed))
            h = c.norm(x + c.context(x, valid))
            baseline = c.decoder(h)
        r, _ = self.residual(h)
        g = self.gate(h if self.dynamic else torch.ones_like(h)).sigmoid()
        z = baseline + g * 8 * self.delta(r).tanh()
        out = torch.zeros_like(z)
        out[rows, cols] = z[rows, pos[rows, cols]]
        return out


def encode(groups):
    rows = [(p,a) for q in groups for p,a in zip(q.prompts,q.answers,strict=True)]
    n = max(len(p+a)-1 for p,a in rows)
    x = torch.zeros(len(rows),n,dtype=torch.long)
    y = torch.zeros_like(x)
    obs = torch.zeros_like(x,dtype=torch.bool)
    target = torch.zeros_like(obs)
    for i,(p,a) in enumerate(rows):
        s=p+a
        x[i,:len(s)-1]=torch.tensor(list(s[:-1]))
        y[i,:len(s)-1]=torch.tensor(list(s[1:]))
        obs[i,:len(s)-1]=True
        target[i,len(p)-1:len(s)-1]=True
    return x,y,obs,target


@torch.no_grad()
def assess(model, panels, old, code):
    model.eval()
    out={"code_bpb":float(loss(model,code))/math.log(2),
         "old":evaluate(model,old), "new":{}}
    model.eval()
    for key,qs in panels.items():
        records=[]
        nll,n=0.,0
        for i in range(0,len(qs),4):
            group=qs[i:i+4]
            x,y,obs,target=encode(group)
            nll+=float(F.cross_entropy(model(x,mask=obs)[target],y[target],reduction="sum"))
            n+=int(target.sum())
            generated=_greedy(model,[p for q in group for p in q.prompts],limit=16)
            for j,q in enumerate(group):
                pred=generated[j*4:j*4+4]
                records.append({"prompts":[p.hex() for p in q.prompts],
                                "references":[a.hex() for a in q.answers],
                                "outputs":[p.hex() for p in pred],
                                **score(q,pred),**diagnostic(model,q)})
        out["new"][key]={"exact":sum(r["exact"] for r in records),
                         "strict":sum(r["strict"] for r in records),
                         "n":len(records)*4, "quadrup":len(records),"bpb":nll/n/math.log(2),
                         "directed":sum(r["directed"] for r in records)/len(records),
                         "relevant_tv":sum(r["relevant_tv"] for r in records)/len(records),
                         "nuisance_tv":sum(r["nuisance_tv"] for r in records)/len(records),
                         "records":records}
    return out


def digest_batch(d,b):
    for x in b:
        d.update(x.numpy().tobytes())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--seeds",type=int,nargs="+",default=[1531,1537])
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    panels={f"{fam}_{part}":build(55001+i*101+j,fam,part,8)
            for i,fam in enumerate(("sub","square_add"))
            for j,part in enumerate(("short","renamed","overwritten"))}
    test_prompts={p for qs in panels.values() for q in qs for p in q.prompts}
    result=[]
    for seed in a.seeds:
        data=SequenceData(seed)
        train=[q for i,fam in enumerate(("sub","square_add"))
               for j,part in enumerate(("short","renamed"))
               for q in build(seed+i*100+j,fam,part,32)]
        assert len({p for q in train for p in q.prompts})==len(train)*4
        assert not test_prompts.intersection(p for q in train for p in q.prompts)
        code,manifest=independent_code(data)
        old={t:data.batch(t,split="held",batch_size=24,rng=random.Random(55442+i))
             for i,t in enumerate(TASKS)}
        warm=assess(fresh(),panels,old,code)
        for mode in ("full","static","dynamic"):
            torch.manual_seed(seed)
            model=fresh() if mode=="full" else ResidualState(mode=="dynamic")
            if mode!="full":
                # Zero adapter is an exact initial behavior preservation check.
                x=code[0][:2]
                with torch.no_grad():
                    assert torch.equal(model(x),model.base(x))
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
            rng=random.Random(seed+432)
            rs={t:random.Random(seed*100+i) for i,t in enumerate(TASKS)}
            sha=hashlib.sha256()
            counts={t:0 for t in ("new",*TASKS)}
            curve=[]
            start=perf_counter()
            model.train()
            for step in range(a.steps):
                batch=encode(rng.sample(train,2))
                x,y,obs,target=batch
                digest_batch(sha,batch)
                counts["new"]+=int(target.sum())
                replay={t:data.batch(t,batch_size=4 if t=="language" else 2,rng=rs[t])
                        for t in TASKS}
                for t,b in replay.items():
                    digest_batch(sha,b)
                    counts[t]+=int(b[-1].sum())
                opt.zero_grad(set_to_none=True)
                nll=F.cross_entropy(model(x,mask=obs)[target],y[target])
                oldloss={t:loss(model,replay[t]) for t in TASKS}
                total=nll+.4*oldloss["language"]+.1*sum(oldloss[t] for t in TASKS[1:])
                assert torch.isfinite(total)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if (step+1)%20==0:
                    curve.append([step+1,float(nll.detach()),float(oldloss["language"].detach())])
            final=assess(model,panels,old,code)
            weights=a.out/f"{seed}_{mode}.npz"
            np.savez_compressed(weights,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row={"seed":seed,"mode":mode,"updates":a.steps,"targets":counts,
                 "train_prompts":len(train)*4,"training_sha256":sha.hexdigest(),
                 "total_parameters":sum(p.numel() for p in model.parameters()),
                 "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
                 "weights":weights.name,"weights_sha256":hashlib.sha256(weights.read_bytes()).hexdigest(),
                 "seconds":perf_counter()-start,"warm":warm,"final":final,"curve":curve}
            if mode!="full":
                assert row["training_sha256"]==result[-1]["training_sha256"]
            result.append(row)
            (a.out/"results.json").write_text(json.dumps({"rows":result,"actual_optimizer_updates":sum(r["updates"] for r in result),
                "generation_cap":16,"source_manifest":data.manifest(),"independent_code":manifest,
                "base_sha256":hashlib.sha256(BASE.read_bytes()).hexdigest(),
                "scope":"frozen shared state residual; matched static/dynamic, full fine tune is unmatched parameter reference; restricted generated CPython syntax"},allow_nan=False,separators=(",",":"))+"\n")
            print(seed,mode,row["seconds"],final["code_bpb"],{k:(v["exact"],v["strict"],round(v["bpb"],4)) for k,v in final["new"].items()},flush=True)


if __name__=="__main__":
    main()
