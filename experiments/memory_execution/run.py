"""Train adaptive memory reads and their information-matched control."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_data import SequenceData
from agi_ai.trajectory_learning import encode, sample_pair
from experiments.memory_execution.model import ExecutionMemory

DIGITS = set(b"0123456789")


def noncopy(p):
    return bool((set(p.answer()) & DIGITS) - set(p.prompt()))


def pairs(rng, split, n, forbidden=()):
    seen = set(forbidden)
    rows = []
    for _ in range(50000):
        p, q = sample_pair(rng, split)
        if not (noncopy(p) and noncopy(q)):
            continue
        if p.prompt() in seen or q.prompt() in seen:
            continue
        rows.extend((p, q))
        seen.update((p.prompt(), q.prompt()))
        if len(rows) == 2*n:
            return rows
    raise RuntimeError("too few noncopy pairs")


def metrics(answers, guesses):
    flags = [a == b for a, b in zip(answers, guesses, strict=True)]
    return {"n": len(flags), "exact": sum(flags),
                "both": sum(a and b for a, b in zip(flags[::2], flags[1::2]))}


def behavior_loss(model, batch):
    x, y, obs, mask = batch
    return F.cross_entropy(model(x, mask=obs)[mask], y[mask])


def old_loss(model, batch):
    x, y, mask = batch
    logits = model(x)
    return F.cross_entropy(logits[mask], y[mask])


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    total, count, guesses = 0., 0, []
    for i in range(0, len(rows), 16):
        chunk = rows[i:i+16]
        batch = encode(chunk)
        n = int(batch[-1].sum())
        total += float(behavior_loss(model, batch))*n
        count += n
        guesses.extend(_greedy(model, [p.prompt() for p in chunk], limit=12))
    return dict(**metrics([p.answer() for p in rows], guesses),
                bpb=total/count/math.log(2),
                raw=[{"prompt": p.prompt().decode(), "answer": p.answer().decode(),
                          "generated": g.hex()} for p,g in zip(rows, guesses, strict=True)])


@torch.no_grad()
def old_scores(model, held):
    result = {}
    for name, (x,y,m) in held.items():
        logits = model(x)
        result[name] = {"bpb": float(F.cross_entropy(logits[m], y[m]))/math.log(2),
                            "exact": int((logits[m].argmax(-1)==y[m]).sum()),
                            "n": int(m.sum())}
    return result


def baselines(rows, train):
    expected = [p.answer() for p in rows]
    def nearest(p):
        return min(train, key=lambda q:
                   abs(p.start-q.start)+abs(len(p.operations)-len(q.operations))*10
                   + sum(10*(x!=y)+abs(a-b) for (x,a),(y,b) in
                         zip(p.operations, q.operations))).answer()
    return {"nearest": metrics(expected, [nearest(p) for p in rows]),
                "byte_copy_bound": metrics(expected, [b"" for p in rows]),
                "executed_oracle": metrics(expected, expected)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seeds", nargs="+", type=int, default=[509, 521])
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    args=p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    panels, forbidden = {}, set()
    for i, split in enumerate(("seen","composition","depth3","api")):
        panels[split] = pairs(random.Random(906+i), split, 24, forbidden)
        forbidden.update(p.prompt() for p in panels[split])
    records=[]
    for seed in args.seeds:
        rng=random.Random(seed)
        data=SequenceData(seed, context=64)
        train=pairs(rng,"train",180,forbidden)
        batches=[]
        for step in range(args.steps):
            indices = [2*rng.randrange(len(train)//2) for _ in range(6)]
            rows = [r for i in indices for r in train[i:i+2]]
            task=("semantic","memory","correction")[step%3]
            batches.append((encode(rows),data.batch("language",batch_size=4,rng=rng),
                            data.batch(task,batch_size=8,rng=rng),task))
        held={name:data.batch(name,split="held",batch_size=32,rng=random.Random(884))
              for name in ("language","semantic","memory","correction")}
        baseline = {name:baselines(v,train) for name,v in panels.items()}
        for adaptive in (False,True):
            torch.manual_seed(seed)
            model=ExecutionMemory(adaptive=adaptive)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            start=perf_counter()
            curve=[]
            for i,(batch,code,old,task) in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                loss=behavior_loss(model,batch)
                aux=old_loss(model,code)
                oldtask=old_loss(model,old)
                objective=loss+.5*aux+.5*oldtask
                assert torch.isfinite(objective)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if (i+1)%40==0 or i+1==args.steps:
                    curve.append([i+1,float(loss.detach()),float(aux.detach()),float(oldtask.detach())])
            elapsed=perf_counter()-start
            file=f"seed{seed}_{'adaptive' if adaptive else 'fixed'}.npz"
            path=args.out/file
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row={"seed": seed,"adaptive": adaptive,"hops": model.hops,"updates": args.steps,
                     "parameters": sum(p.numel() for p in model.parameters()),
                     "seconds": elapsed,"curve": curve,"unique_train": len(train),
                     "behavior_exposures": args.steps*12,
                     "behavior_target_bytes": sum(int(b[0][-1].sum()) for b in batches),
                     "code_target_bytes": sum(int(b[1][-1].sum()) for b in batches),
                     "old_task_targets": {t:sum(int(b[2][-1].sum()) for b in batches if b[3]==t)
                                       for t in ("semantic","memory","correction")},
                     "panels": {k:evaluate(model,v) for k,v in panels.items()},
                     "baselines": baseline,"old": old_scores(model,held),"weight": file,
                     "weight_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            records.append(row)
            result={"actual_optimizer_updates": sum(r["updates"] for r in records),
                        "rows": records,"manifest": data.manifest(),"generation_limit": 12,
                        "scope": "bounded CPython calls, noncopy paired, no parser or oracle at inference"}
            (args.out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
            print(seed,adaptive,round(elapsed,2),{k:(v["exact"],v["both"],round(v["bpb"],3))
                  for k,v in row["panels"].items()},row["old"],flush=True)


if __name__=="__main__":
    main()
