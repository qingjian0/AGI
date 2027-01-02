"""Sequential operator acquisition: addition-only kernel -> unseen subtraction.

Source training never sees any subtraction labels. One new glyph chart is
randomly initialized; freeze the shared kernel and old glyph parameters.
Matched adaptation compares that frozen kernel to a random frozen kernel.
"""
import gzip
import hashlib
import json

import numpy as np
import torch

from agi_ai.causal_computation import digit_tensor
from agi_ai.native_multioperation import SharedDecimalCell
from experiments.native_multioperation_cell.run import (
    ROOT,
    SEEDS,
    evaluate,
    labels,
    panel,
    stress,
    training,
    trajectories,
)

SOURCE_STEPS=600
NEW_STEPS=300


def train_step(m,opt,batch):
    digits=digit_tensor([(str(a).encode(),str(b).encode()) for a,b,_ in batch],width=2)
    ops=torch.tensor([o for _,_,o in batch])
    y,s,l=labels(batch)
    loss=m.objective(digits,ops,y,s,l)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach())


def write(m,path):
    np.savez_compressed(path,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    ps,ss,ws=panel(),stress(),list(trajectories())
    rows, evidence=[],[]
    chart_names=("coordinates","initial","sign","leading")
    for seed in SEEDS:
        source=[[(a,b,0) for a,b,_ in batch] for batch in training(seed+78900)[:SOURCE_STEPS]]
        new=[[(a,b,1) for a,b,_ in batch] for batch in training(seed+98700)[:NEW_STEPS]]
        torch.manual_seed(seed+120000)
        m=SharedDecimalCell(anchored=True)
        opt=torch.optim.AdamW(m.parameters(),lr=.04)
        for batch in source:
            loss=train_step(m,opt,batch)
        # Reset the unused subtraction chart. This model has never seen minus labels.
        with torch.no_grad():
            for name in chart_names:
                p=getattr(m,name)
                p[1].copy_(torch.randn_like(p[1])*.1)
        path=ROOT/f'{seed}_source_add.npz'
        h=write(m,path)
        results,raw=evaluate(m,ps,ss,ws)
        row={"seed":seed,"mode":"source_add","steps":SOURCE_STEPS,
             "params":sum(p.numel() for p in m.parameters()),
             "training_pairs":SOURCE_STEPS*len(source[0]),
             "data_sha256":hashlib.sha256(json.dumps(source).encode()).hexdigest(),
             "weight_sha256":h,"loss":loss,"results":results}
        rows.append(row)
        evidence.append(raw)
        print(seed,'source_add',results,flush=True)
        old={k:v.detach().clone() for k,v in m.state_dict().items()}
        for mode in ("novel_random_kernel","novel_learned_kernel"):
            torch.manual_seed(seed+310000)
            cand=SharedDecimalCell(anchored=False)
            with torch.no_grad():
                for name in chart_names:
                    getattr(cand,name).copy_(old[name])
                if mode=="novel_learned_kernel":
                    cand.kernel.copy_(old['kernel'])
            frozen=cand.kernel.detach().clone()
            cand.kernel.requires_grad_(False)
            # Sliced old glyph values are restored each step, so no update or weight decay drift.
            opt=torch.optim.AdamW([p for p in cand.parameters() if p.requires_grad],lr=.06)
            for batch in new:
                loss=train_step(cand,opt,batch)
                with torch.no_grad():
                    for name in chart_names:
                        getattr(cand,name)[0].copy_(old[name][0])
            assert torch.equal(cand.kernel,frozen)
            assert all(torch.equal(getattr(cand,k)[0],old[k][0]) for k in chart_names)
            h=write(cand,ROOT/f'{seed}_{mode}.npz')
            results,raw=evaluate(cand,ps,ss,ws)
            rows.append({"seed":seed,"mode":mode,"steps":NEW_STEPS,
                         "params":sum(p.numel() for p in cand.parameters()),
                         "effective_trainable":sum(getattr(cand,k)[1].numel() for k in chart_names),
                         "training_pairs":NEW_STEPS*len(new[0]),
                         "data_sha256":hashlib.sha256(json.dumps(new).encode()).hexdigest(),
                         "weight_sha256":h,"loss":loss,"source_weight_sha256":rows[-1]['weight_sha256'] if mode=='novel_random_kernel' else row['weight_sha256'],
                         "coordinates":cand.coordinates.argmax(-1).tolist(),"initial":cand.initial.argmax(-1).tolist(),
                         "results":results})
            evidence.append(raw)
            print(seed,mode,results,flush=True)
        (ROOT/'novel.json').write_text(json.dumps(rows,indent=2)+'\n')
        (ROOT/'novel_evidence.json.gz').write_bytes(gzip.compress(json.dumps(evidence).encode(),mtime=0))


if __name__=='__main__':
    main()
