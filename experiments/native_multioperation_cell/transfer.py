"""Learn operation coordinate maps through a frozen shared kernel.

Both glyph maps, initial states and terminal readouts reset to random.
Only the learned digit kernel is transferred; compare random frozen kernel.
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

STEPS = 300


def main():
    torch.set_num_threads(1)
    ps, ss, ws = panel(), stress(), list(trajectories())
    rows, raw = [], []
    for seed in SEEDS:
        path = ROOT/f'{seed}_anchored.npz'
        with np.load(path) as w:
            kernel = torch.from_numpy(w['kernel'])
        stream = training(seed+430000)[:STEPS]
        datahash = hashlib.sha256(json.dumps(stream).encode()).hexdigest()
        for mode in ("random_frozen", "learned_frozen"):
            torch.manual_seed(seed+100000)
            m = SharedDecimalCell(recurrent=True,anchored=False)
            if mode == "learned_frozen":
                with torch.no_grad():
                    m.kernel.copy_(kernel)
            frozen = m.kernel.detach().clone()
            m.kernel.requires_grad_(False)
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.06)
            for step,batch in enumerate(stream,1):
                digits=digit_tensor([(str(a).encode(),str(b).encode()) for a,b,_ in batch],width=2)
                ops=torch.tensor([o for _,_,o in batch])
                y,s,l=labels(batch)
                loss=m.objective(digits,ops,y,s,l)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step%100==0:
                    print(seed,mode,step,float(loss.detach()),flush=True)
            assert torch.equal(frozen,m.kernel)
            p=ROOT/f'{seed}_{mode}.npz'
            np.savez_compressed(p,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
            results,evidence=evaluate(m,ps,ss,ws)
            row={"seed":seed,"mode":mode,"steps":STEPS,
                 "params":sum(v.numel() for v in m.parameters()),
                 "trainable":sum(v.numel() for v in m.parameters() if v.requires_grad),
                 "training_pairs":STEPS*len(stream[0]),"data_sha256":datahash,
                 "weight_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                 "source_weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                 "coordinates":m.coordinates.argmax(-1).tolist(),
                 "initial":m.initial.argmax(-1).tolist(),"results":results}
            rows.append(row)
            raw.append(evidence)
            print(seed,mode,results,flush=True)
            (ROOT/'transfer.json').write_text(json.dumps(rows,indent=2)+'\n')
            (ROOT/'transfer_evidence.json.gz').write_bytes(gzip.compress(json.dumps(raw).encode(),mtime=0))


if __name__=='__main__':
    main()
