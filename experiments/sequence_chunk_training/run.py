"""Compare reset, detached state, and end-to-end state gradient on matched bytes."""
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent
SEEDS = (271, 277, 281)
CHUNK = 64
WIDTH = 32
STEPS = 60
TASKS = ("semantic", "memory", "correction")


def model_from(path):
    model = UnifiedSequence(width=WIDTH, memory=True)
    with np.load(path, allow_pickle=False) as weights:
        model.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
    return model


def loss_stream(model, x, y, mode):
    state = None
    losses = []
    for pos in range(0, x.shape[1], CHUNK):
        if mode == "reset":
            state = None
        elif mode == "detached" and state is not None:
            state = state.detach()
        logits, state = model.advance(x[:,pos:pos+CHUNK], state)
        losses.append(F.cross_entropy(logits.flatten(0,1), y[:,pos:pos+CHUNK].reshape(-1)))
    return torch.stack(losses).mean()


@torch.no_grad()
def eval_long(model, data, seed):
    rng = random.Random(seed)
    scores=[]
    for key, starts in data.held_starts.items():
        doc = data.docs[key]
        windows=[doc[(i:=rng.choice(starts)):i+data.context+1] for _ in range(16)]
        x=torch.tensor([list(w[:-1]) for w in windows],dtype=torch.long)
        y=torch.tensor([list(w[1:]) for w in windows],dtype=torch.long)
        rows={"module":key}
        for m in ("reset","full"):
            rows[m+"_bpb"]=float(loss_stream(model,x,y,m))/math.log(2)
        scores.append(rows)
    return scores


def main():
    torch.set_num_threads(1)
    path=ROOT/"unified_sequence"/"delta_joint.npz"
    rows=[]
    for seed in SEEDS:
        data=SequenceData(seed,context=256)
        held={t:data.batch(t,split="held",batch_size=64,rng=random.Random(seed+10+i))
              for i,t in enumerate(TASKS)}
        rngs={t:random.Random(seed+1000+i) for i,t in enumerate(("language",)+TASKS)}
        batches=[]
        for _ in range(STEPS):
            batches.append({t:data.batch(t,split="train",batch_size=8,rng=rngs[t])
                            for t in rngs})
        warm=model_from(path)
        initial={"long_code":eval_long(warm,data,seed+999),"tasks":evaluate(warm,held)}
        for mode in ("reset","detached","full"):
            model=model_from(path)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            start=perf_counter()
            counts={t:0 for t in rngs}
            for batch in batches:
                opt.zero_grad(set_to_none=True)
                x,y,m=batch["language"]
                obj=loss_stream(model,x,y,mode)
                assert m.all()
                counts["language"]+=int(m.sum())
                aux=[]
                for t in TASKS:
                    x,y,m=batch[t]
                    end=int(m.nonzero()[:,1].max())+1
                    logits=model(x[:,:end])
                    aux.append(F.cross_entropy(logits[m[:,:end]],y[:,:end][m[:,:end]]))
                    counts[t]+=int(m.sum())
                loss=(obj+torch.stack(aux).sum())/4
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            elapsed=perf_counter()-start
            row={"seed":seed,"mode":mode,"updates":STEPS,"initial":initial,
                 "held_long_code":eval_long(model,data,seed+999),"held_tasks":evaluate(model,held),
                 "supervised_target_bytes":counts,"train_seconds":elapsed,
                 "source_manifest":data.manifest()}
            if seed==SEEDS[0]:
                p=OUT/f"{mode}.npz"
                np.savez_compressed(p,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
                row["checkpoint_sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
                reloaded=model_from(p)
                for k,v in model.state_dict().items():
                    assert torch.equal(v,reloaded.state_dict()[k])
            rows.append(row)
            print(seed,mode,[(r["module"],round(r["full_bpb"],4)) for r in row["held_long_code"]],
                  {t:row["held_tasks"][t]["greedy_exact"] for t in TASKS},flush=True)
    out={"initial_checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
         "parameters":sum(p.numel() for p in model_from(path).parameters()),
         "updates":len(rows)*STEPS,"rows":rows,
         "scope":"one inherited checkpoint; three paired fresh sample streams; identical task exposures"}
    (OUT/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
