"""Frozen operator sharpening, all settings fixed before held inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from experiments.learned_state_operator.run import (
    OPS,
    InducedOperator,
    N,
    analytic,
    generate,
    tensors,
)

# Fixed sweep, no holdout selection. Assignment adds explicit bijection prior.
TEMPERATURES = (1.0, 0.5, 0.2, 0.1, 0.05)
MODES = tuple(f"soft_{t}" for t in TEMPERATURES) + ("row_argmax", "sinkhorn", "assignment")
OUT = Path(__file__).parent


def kernels(logits):
    result = {f"soft_{t}": (logits/t).softmax(-1) for t in TEMPERATURES}
    result["row_argmax"] = F.one_hot(logits.argmax(-1), N).float()
    logk = logits/.2
    for _ in range(20):
        logk = logk - torch.logsumexp(logk, -1, keepdim=True)
        logk = logk - torch.logsumexp(logk, -2, keepdim=True)
    result["sinkhorn"] = logk.softmax(-1)
    array = logits.numpy()
    hard = np.zeros_like(array)
    for idx in np.ndindex(array.shape[:-2]):
        r, c = linear_sum_assignment(-array[idx])
        hard[idx][r,c] = 1.
    result["assignment"] = torch.from_numpy(hard)
    return result


def nonbijective(rng, count, depth):
    # Reuse held support partition, replace observed transition values and
    # true outputs with an unfamiliar many-to-one square family.
    ex, start, chain, _, _ = generate(rng, count,depth,"seen")
    a = rng.integers(1,N,size=(count,OPS))
    b = rng.integers(0,N,size=(count,OPS))
    ex[...,1]=(a[...,None]*ex[...,0]**2+b[...,None])%N
    h=start.copy()
    no_lookup=np.ones_like(h,dtype=bool)
    for op in chain.T:
        r=np.arange(count)
        no_lookup &= (h[...,None]!=ex[r,op,None,:,0]).all(-1)
        h=(a[r,op,None]*h**2+b[r,op,None])%N
    return ex,start,chain,h,no_lookup


@torch.no_grad()
def score(model,batch):
    ex,start,chain,out,no_lookup = batch
    context=model.pair(model.embedding(tensors(ex)[0]).flatten(-2)).mean(-2)
    logits=model.kernel(context).reshape(-1,OPS,N,N)
    h0=F.one_hot(tensors(start)[0],N).float()
    row=torch.arange(len(ex))
    reports={}
    for name,k in kernels(logits).items():
        h=h0
        for op in tensors(chain)[0].unbind(-1):
            h=torch.bmm(h,k[row,op])
        guess=h.argmax(-1).numpy()
        correct=guess==out
        tv=(h[:,0]-h[:,1]).abs().sum(-1)/2
        different=(out[:,0]!=out[:,1])
        reports[name]={"correct":int(correct.sum()),"paired_correct":int(correct.all(-1).sum()),
                       "no_lookup_correct":int((correct&no_lookup).sum()),
                       "tv_mean":float(tv.mean()),
                       "tv_true_distinct":float(tv[different].mean()) if different.any() else None,
                       "row_entropy":float(-(k*k.clamp_min(1e-12).log()).sum(-1).mean()),
                       "column_error":float((k.sum(-2)-1).abs().mean())}
    pred,valid=analytic(ex,start,chain)
    return {"n":int(out.size),"pairs":len(ex),"distinct_targets":int(different.sum()),
            "no_lookup":int(no_lookup.sum()),
            "analytic_affine":{"correct":int(((pred==out)&valid[:,None]).sum()),
                               "abstain":int((~valid).sum()*2)},
            "true_transition_oracle":{"correct":int(out.size),"paired_correct":len(ex)},
            "settings":reports}


def main():
    torch.set_num_threads(1)
    rows=[]
    for seed in (601,607):
        path=OUT.parent/"learned_state_operator"/f"weights_{seed}_kernel.npz"
        model=InducedOperator(True).eval()
        with np.load(path,allow_pickle=False) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
        rng=np.random.default_rng(seed+5700)
        panels=[]
        for family in ("seen","held_affine","nonlinear","nonbijective"):
            for depth in (1,4,8,16):
                batch=(nonbijective(rng,256,depth) if family=="nonbijective"
                       else generate(rng,256,depth,family))
                panels.append({"family":family,"depth":depth,
                               "manifest":hashlib.sha256(b"".join(a.tobytes() for a in batch)).hexdigest(),
                               **score(model,batch)})
        rows.append({"seed":seed,"data_seed":seed+5700,
                     "weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"panels":panels})
    (OUT/"results.json").write_text(json.dumps({"actual_optimizer_updates":0,
                                               "fixed_settings":list(MODES),"rows":rows},
                                              indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
