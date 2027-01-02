"""Finite FP32 margin check for hard routing under stated grammar priors.

The check is over every relative age and both occupancy bits up to depth
256, not a sample of programs. Mathematical inequalities are sufficient
for a hard-routing induction, but this is not a claim about arbitrary
floating-point depths, soft memory, or raw lexical parsing.
"""
import json

import numpy as np
import torch

from experiments.scope_structural_generalization.run import HERE, SEEDS


def margins(weights, depth=256):
    d = torch.arange(1,depth+1)
    age = d / (d+1.)
    absent = torch.stack([age,torch.zeros_like(age),torch.zeros_like(age)],-1)
    present = absent.clone()
    present[:,-1]=1
    top0 = torch.tensor([0.,1.,0.])
    top1 = torch.tensor([0.,1.,1.])

    def score(i,x):
        return (weights[i]*x).sum(-1)

    l0=score(0,absent)
    l1=score(0,present)
    u0=score(1,absent)
    u1=score(1,present)
    r0=score(2,absent)
    r1=score(2,present)
    checks={
        "local_top_declared": score(0,top1)-torch.maximum(l0.max(),l1.max()),
        "up_nearest_age": (u1[:-1]-u1[1:]).min(),
        "up_declared_beats_other":u1.min()-torch.stack([u0.max(),score(1,top0),score(1,top1)]).max(),
        "read_top_when_declared":score(2,top1)-torch.maximum(r0.max(),r1.max()),
        "read_nearest_age":(r1[:-1]-r1[1:]).min(),
        "read_declared_when_top_absent":r1.min()-torch.maximum(r0.max(),score(2,top0)),
    }
    return {k:float(v) for k,v in checks.items()}


def real_conditions(w):
    # Strict sufficient conditions in real arithmetic, d/(d+1) in [1/2,1).
    l,c,p=map(float,w[0])
    a,b,q=map(float,w[1])
    r,t,s=map(float,w[2])
    return {
        "local_declared_top":l<0 and c+p>max(l/2,l/2+p),
        "up_nearest_declared":a<0 and a+q>max(a/2,b,b+q),
        "read_nearest_declared":r<0 and t>r/2 and t+s>r/2 and r+s>max(r/2,t),
    }


def main():
    rows=[]
    for seed in SEEDS:
        with np.load(HERE/f"{seed}_1.npz") as weights:
            w=torch.from_numpy(weights["score"])
        m=margins(w)
        condition=real_conditions(w)
        assert all(v>0 for v in m.values()) and all(condition.values())
        rows.append({"seed":seed,"depth_bound":256,"float32_margins":m,
                     "real_sufficient_conditions":condition,
                     "weights":w.tolist()})
        print(seed,m,condition)
    (HERE/"certificate.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
