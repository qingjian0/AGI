"""Causal prediction-error event segmentation vs matched prior entropy."""
import hashlib
import json
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData

from .run import BATCH, OUT, SEEDS, STEPS, EventSequence, counterfactual, episode, evaluate, packed


def run():
    torch.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        rng=random.Random(seed)
        data=SequenceData(seed,context=64)
        held_code=data.batch("language",split="held",batch_size=32,rng=random.Random(seed+15))
        train=[(packed([episode(rng) for _ in range(BATCH)]),
                data.batch("language",batch_size=4,rng=rng)) for _ in range(STEPS)]
        held_rng=random.Random(seed+100000)
        panels={mode:[episode(held_rng,mode) for _ in range(128)]
                for mode in ("train","long","many","overlap")}
        originals=[episode(held_rng) for _ in range(64)]
        panels["paired"]=[r for o in originals for r in (o,counterfactual(o))]
        digest=hashlib.sha256()
        for b,code in train:
            for t in (*b,*code):
                digest.update(t.numpy().tobytes())
        for signal in ("entropy","surprise"):
            torch.manual_seed(seed)
            model=EventSequence(signal=signal)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            start=perf_counter()
            for (x,y,valid,answer),(cx,cy,cm) in train:
                opt.zero_grad(set_to_none=True)
                logits, base=model(x,valid,auxiliary=True)
                raw=valid & ~answer
                loss=F.cross_entropy(logits[answer],y[answer])
                raw_loss=F.cross_entropy(logits[raw],y[raw])
                predictive_loss=F.cross_entropy(base[raw],y[raw])
                code, code_base=model(cx,auxiliary=True)
                code_loss=F.cross_entropy(code[cm],cy[cm])
                base_code_loss=F.cross_entropy(code_base[cm],cy[cm])
                # Identical supervision/forward computations in both arms,
                # including both signal statistics; only chosen signal differs.
                objective=loss+.5*raw_loss+.5*predictive_loss+.5*code_loss+.5*base_code_loss
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                opt.step()
            seconds=perf_counter()-start
            model.eval()
            scores={k:evaluate(model,v) for k,v in panels.items()}
            pair=scores["paired"]["correct_vector"]
            scores["paired"]["both_correct"]=sum(a and b for a,b in zip(
                pair[::2],pair[1::2],strict=True))
            cx,cy,cm=held_code
            with torch.no_grad():
                bpb=float(F.cross_entropy(model(cx)[cm],cy[cm]))/math.log(2)
            path=OUT/f"{seed}_{signal}.npz"
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            rows.append({"seed":seed,"signal":signal,"steps":STEPS,"examples":STEPS*BATCH,
                         "parameters":sum(p.numel() for p in model.parameters()),
                         "code_target_bytes":STEPS*4*64,"training_hash":digest.hexdigest(),
                         "training_seconds":seconds,"held_code_bpb":bpb,"panels":scores,
                         "weights_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
            (OUT/"signal_results.json").write_text(json.dumps({"rows":rows,
                  "updates":sum(r["steps"] for r in rows),"torch":torch.__version__},
                  indent=2,allow_nan=False)+"\n")
            print(seed,signal,seconds,bpb,{k:(v["correct"],round(v["boundary_auc"],3))
                  for k,v in scores.items()},scores["paired"]["both_correct"],flush=True)


if __name__=="__main__":
    run()
