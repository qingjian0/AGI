"""Single shared raw-byte decoder, joint capability training and held evaluation."""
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

from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence

TASKS = ("language", "semantic", "memory", "correction")


def score(model, data, device="cpu"):
    x, y, mask = (v.to(device) for v in data)
    logits = model(x)
    losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)
    loss = losses[mask].mean()
    assert torch.isfinite(loss) and mask.any()
    return loss, logits


@torch.no_grad()
def greedy(model, x, y, mask):
    """Use only prompt and previously generated target bytes, never teacher truth."""
    generated = x.clone()
    correct = torch.ones(x.size(0), dtype=torch.bool, device=x.device)
    # Each row must have one contiguous answer span, possibly including newline.
    counts = mask.sum(1)
    first = mask.long().argmax(1)
    assert (counts > 0).all()
    for i in range(len(x)):
        start, count = int(first[i]), int(counts[i])
        assert mask[i, start:start+count].all()
        generated[i, start+1:] = 0
    for offset in range(int(counts.max())):
        active = counts > offset
        pos = first + offset
        width = int(pos[active].max()) + 1
        logits = model(generated[:, :width])
        rr = torch.arange(len(x), device=x.device)[active]
        guess = logits[rr, pos[active]].argmax(-1)
        correct[active] &= guess == y[rr, pos[active]]
        update = active & (pos+1 < x.shape[1])
        generated[update, pos[update]+1] = logits[
            torch.arange(len(x), device=x.device)[update], pos[update]].argmax(-1)
    return int(correct.sum()), len(correct)


@torch.no_grad()
def evaluate(model, held):
    model.eval()
    rows = {}
    for task, batch in held.items():
        x, y, mask = batch
        loss, logits = score(model, batch)
        correct = (logits.argmax(-1) == y) & mask
        row = {"bpb": float(loss)/math.log(2), "correct_bytes": int(correct.sum()),
               "target_bytes": int(mask.sum()), "teacher_exact": int((correct.sum(1)==mask.sum(1)).sum()),
               "n": len(x)}
        if task != "language":
            row["greedy_exact"], _ = greedy(model, x, y, mask)
        rows[task] = row
    model.train()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=192)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[151, 157, 163])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    result = []
    for seed in args.seeds:
        data = SequenceData(seed=seed, context=args.context)
        # Separate RNGs per task make exposure identical between models and arms.
        held = {t: data.batch(t, split="held", batch_size=32, rng=random.Random(80000+seed+i))
                for i, t in enumerate(TASKS)}
        batches = []
        r = [random.Random(10000+seed+i) for i in range(len(TASKS))]
        for _ in range(args.steps):
            batches.append({t:data.batch(t, split="train", batch_size=args.batch, rng=r[i])
                            for i,t in enumerate(TASKS)})
        for mode in ("gru_joint", "delta_joint", "delta_language"):
            torch.manual_seed(seed)
            model=UnifiedSequence(width=args.width, memory=mode!="gru_joint")
            opt=torch.optim.AdamW(model.parameters(), lr=.003)
            counts={t:0 for t in TASKS}
            curve=[]
            started=perf_counter()
            for i, batch in enumerate(batches):
                selected=TASKS if mode!="delta_language" else ("language",)
                # Equal language exposures for all arms, equal four-task exposure
                # for architecture comparison; language-only has lower compute.
                opt.zero_grad(set_to_none=True)
                components=[]
                for t in selected:
                    x,y,m = batch[t]
                    length = int(m.nonzero()[:,1].max())+1
                    x,y,m = x[:,:length],y[:,:length],m[:,:length]
                    task_loss,_ = score(model,(x,y,m))
                    components.append(task_loss)
                    counts[t]+=int(m.sum())
                loss=torch.stack(components).mean()
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if (i+1)%20==0 or i==args.steps-1:
                    curve.append({"step":i+1,"losses":{t:float(v.detach()) for t,v in zip(selected,components,strict=True)}})
            elapsed=perf_counter()-started
            row={"seed":seed,"mode":mode,"parameters":sum(p.numel() for p in model.parameters()),
                 "steps":args.steps,"supervised_bytes":counts,"train_seconds":elapsed,"curve":curve,
                 "held":evaluate(model,held)}
            if seed==args.seeds[0]:
                path=args.out/f"{mode}.npz"
                np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
                other=UnifiedSequence(width=args.width,memory=mode!="gru_joint")
                with np.load(path) as w:
                    other.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
                assert evaluate(other,held)==row["held"]
                row["weight_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            result.append(row)
            print(json.dumps(row),flush=True)
            (args.out/"results.json").write_text(json.dumps({"rows":result,
                "manifest":data.manifest(),"context":args.context,"batch_per_task":args.batch,
                "width":args.width,"torch":torch.__version__,"device":"CPU","threads":1},indent=2)+"\n")


if __name__=="__main__":
    main()
