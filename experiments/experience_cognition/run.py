"""Train a single shared byte decoder on changing-world observations and code."""
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.experience_cognition import batch, intervention, sample, scramble
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import evaluate

OUT = Path(__file__).parent
ROOT = OUT.parent
SEEDS = (301, 307, 311)
STEPS = 150
BATCH = 24
MODES = ("observed", "scrambled")
PANEL = (("one", 1, False, False), ("two", 2, False, False),
         ("three", 3, False, False), ("four", 4, False, False),
         ("plan_two", 2, True, False), ("plan_four", 4, True, False),
         ("incomplete", 2, False, True))


def load(path):
    model = UnifiedSequence(width=32, memory=True)
    with np.load(path, allow_pickle=False) as weights:
        model.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
    return model


def logits(model, rows):
    x, mask, y = batch(rows)
    pred = model(x, mask)
    return pred[torch.arange(len(x)), mask.sum(1)-1], y


def panel(seed):
    rng = random.Random(seed)
    held = {}
    for name,depth,plan,incomplete in PANEL:
        held[name] = [sample(rng, "held", depth, plan, incomplete) for _ in range(128)]
    pairs = []
    while len(pairs) < 128:
        ep = sample(rng, "held", rng.randrange(1, 5))
        changed = intervention(ep, rng)
        if changed is not None:
            pairs.append((ep, changed))
    return held,pairs


def most_common(ep):
    counts = Counter(ep.current[i] for i in ep.current_order if i not in ep.missing)
    return ord(str(counts.most_common(1)[0][0]))


@torch.no_grad()
def assess(model, panels):
    held,pairs = panels
    model.eval()
    out = {}
    for name,episodes in held.items():
        labels, preds = [], []
        for j in range(0,len(episodes),32):
            l,y = logits(model,[(ep.render(),ep.answer()) for ep in episodes[j:j+32]])
            preds.extend(l.argmax(-1).tolist())
            labels.extend(y.tolist())
        true = sum(a==b for a,b in zip(preds,labels,strict=True))
        row = {"correct":true, "n":len(labels),
               "old_world":sum(ep.answer(ep.old)==y for ep,y in zip(episodes,labels,strict=True)),
               "oracle":sum(ep.answer()==y for ep,y in zip(episodes,labels,strict=True)),
               "majority_label":max(Counter(labels).values()),
               "abstain_correct":sum(p==y==ord("?") for p,y in zip(preds,labels,strict=True)),
               "abstain_predicted":sum(p==ord("?") for p in preds),
               "abstain_required":labels.count(ord("?"))}
        if not name.startswith("plan"):
            row["visible_mode"] = sum(most_common(ep)==y for ep,y in zip(episodes,labels,strict=True))
        out[name] = row
    rows = [(ep.render(t),ep.answer(t)) for ep,alt in pairs for t in (ep.current,alt)]
    preds = []
    for j in range(0,len(rows),32):
        p,_ = logits(model,rows[j:j+32])
        preds.extend(p.argmax(-1).tolist())
    out["intervention"] = {"pair_n":len(pairs),
                          "both_correct":sum(preds[j]==rows[j][1] and preds[j+1]==rows[j+1][1]
                                             for j in range(0,len(rows),2)),
                          "changed_prediction":sum(preds[j]!=preds[j+1] for j in range(0,len(rows),2)),
                          "correct":sum(p==row[1] for p,row in zip(preds,rows,strict=True)),
                          "n":len(rows), "oracle_both_correct":len(pairs)}
    return out


def main():
    torch.set_num_threads(1)
    initial_path = ROOT/"unified_sequence"/"delta_joint.npz"
    rows = []
    for seed in SEEDS:
        rng = random.Random(seed+1000)
        corrupt = random.Random(seed+2000)
        cr = random.Random(seed+3000)
        data = SequenceData(seed,context=128)
        held_old = {t:data.batch(t,split="held",batch_size=64,rng=random.Random(seed+i+5000))
                    for i,t in enumerate(("language","semantic","memory","correction"))}
        panels = panel(seed+6000)
        base = load(initial_path)
        observed = assess(base,panels)
        prior = evaluate(base,held_old)
        batches=[]
        for _ in range(STEPS):
            episodes=[sample(rng,"train",rng.choice((1,2)),rng.random()<.25,rng.random()<.2)
                      for _ in range(BATCH)]
            good=[(ep.render(),ep.answer()) for ep in episodes]
            shuffled=[(ep.render(scramble(ep,corrupt)),ep.answer()) for ep in episodes]
            batches.append((good,shuffled,data.batch("language",batch_size=8,rng=cr)))
        for idx,mode in enumerate(MODES):
            model=load(initial_path)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            model.train()
            start=perf_counter()
            losses=[]
            for steps,triplet in enumerate(batches,1):
                p,y=logits(model,triplet[idx])
                loss_behavior=F.cross_entropy(p,y)
                x,y,_=triplet[2]
                loss_code=F.cross_entropy(model(x).flatten(0,1),y.flatten())
                loss=loss_behavior+loss_code
                opt.zero_grad(set_to_none=True)
                loss.backward()
                assert torch.isfinite(loss)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if steps % 50 == 0:
                    losses.append({"step":steps,"behavior":float(loss_behavior.detach()),
                                   "code_bpb":float(loss_code.detach())/math.log(2)})
            train_seconds=perf_counter()-start
            after=assess(model,panels)
            old=evaluate(model,held_old)
            row={"seed":seed,"mode":mode,"steps":STEPS,"parameters":sum(p.numel() for p in model.parameters()),
                 "behavior_labels":STEPS*BATCH,"code_target_bytes":STEPS*8*128,
                 "training_seconds":train_seconds,"losses":losses,
                 "initial_behavior":observed,"behavior":after,"initial_old":prior,"old":old,
                 "sources":data.manifest()}
            if seed == SEEDS[0]:
                p=OUT/f"{mode}.npz"
                np.savez_compressed(p,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
                row["weight_sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
                assert assess(load(p),panels)==after
            rows.append(row)
            print(seed,mode,{k:v.get("correct",0) for k,v in after.items()},
                  "paired",after["intervention"]["both_correct"],"code",old["language"]["bpb"],flush=True)
            (OUT/"results.json").write_text(json.dumps({"rows":rows,
                         "updates":sum(r["steps"] for r in rows),
                         "initial_sha256":hashlib.sha256(initial_path.read_bytes()).hexdigest(),
                         "scope":"one inherited initialization; paired data seeds; simulated worlds; exact table oracle",
                         "torch":torch.__version__,"threads":1},indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
