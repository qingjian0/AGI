"""Observe intermediate execution as a causal auxiliary byte prediction, not a trace prompt."""
import argparse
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

from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_data import SequenceData
from agi_ai.trajectory_learning import Pipeline, encode, sample_pair
from agi_ai.unified_sequence import UnifiedSequence


def noncopy(p):
    return bool(set(p.answer()) - set(p.prompt()) - {10})


def boundary(p):
    """Position already observed at which the first actual call has completed."""
    return len(f"{p.start}|{p.operations[0][0]}({p.operations[0][1]})".encode()) - 1


def state_label(p):
    # First call output is within [-45,45]; single-byte auxiliary label.
    value = p.execute()[0]
    assert -64 <= value < 64
    return value + 192


def panel(split, count, rng, forbidden):
    pairs = []
    for _ in range(count * 2000):
        pair = sample_pair(rng, split)
        keys = {p.prompt() for p in pair}
        if keys & forbidden or not all(map(noncopy, pair)):
            continue
        forbidden.update(keys)
        pairs.extend(pair)
        if len(pairs) == count * 2:
            return pairs
    raise RuntimeError(f"not enough noncopy pairs for {split}: {len(pairs)}")


def batch(rows):
    x, y, mask, target = encode(rows)
    return x, y, mask, target, torch.tensor([boundary(p) for p in rows]), torch.tensor(
        [state_label(p) for p in rows]
    )


def losses(model, data, mode):
    x, y, observed, target, positions, labels = data
    logits = model(x, mask=observed)
    final = F.cross_entropy(logits[target], y[target])
    state_logits = logits[torch.arange(len(x)), positions]
    aux = F.cross_entropy(state_logits, labels.roll(1) if mode == "shuffle" else labels)
    return final, aux


def exact_scores(rows, answers):
    truth = [p.answer() for p in rows]
    flags = [a == b for a, b in zip(answers, truth, strict=True)]
    return {"exact": sum(flags), "paired": sum(a and b for a,b in zip(flags[::2], flags[1::2], strict=True)),
            "n": len(flags), "answers": [a.hex() for a in answers]}


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    answers = []
    correct_state = count = 0
    total_nll = 0.
    for i in range(0, len(rows), 16):
        ps = rows[i:i+16]
        x,y,mask,target,pos,labels = batch(ps)
        logits = model(x, mask=mask)
        correct_state += int((logits[torch.arange(len(ps)),pos].argmax(-1)==labels).sum())
        count += int(target.sum())
        total_nll += float(F.cross_entropy(logits[target],y[target],reduction="sum"))
        answers.extend(_greedy(model,[p.prompt() for p in ps],limit=12))
    return {**exact_scores(rows, answers), "state_exact": correct_state, "bpb": total_nll/count/math.log(2)}


def nearest(p, train):
    # Offline parsed-feature matched reference; not part of model inference.
    def distance(q):
        return (abs(p.start-q.start)+sum(abs(a[1]-b[1])+4*(a[0]!=b[0])
                for a,b in zip(p.operations,q.operations)) + 4*abs(len(p.operations)-len(q.operations)))
    return min(train,key=distance).answer()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=320)
    ap.add_argument("--seeds",type=int,nargs="+",default=[733,739])
    ap.add_argument("--out",type=Path,default=Path(__file__).parent)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    forbidden=set()
    panels={k:panel(k,24,random.Random(880+i),forbidden) for i,k in enumerate(("seen","composition","depth3"))}
    result={"rows":[],"held":{k:[{"prompt":p.prompt().hex(),"answer":p.answer().hex(),
                                      "state":p.execute()[0]} for p in ps] for k,ps in panels.items()},
            "fixed_free_limit":12,"steps_per_arm":a.steps}
    for seed in a.seeds:
        rng=random.Random(seed)
        data=SequenceData(seed)
        code_rng=random.Random(seed+20)
        unique={}
        batches=[]
        for _ in range(a.steps):
            rows=[]
            while len(rows)<12:
                pair=sample_pair(rng,"train")
                if any(p.prompt() in forbidden for p in pair):
                    continue
                rows.extend(pair)
            unique.update((p.prompt(),p) for p in rows)
            batches.append((batch(rows),data.batch("language",batch_size=2,rng=code_rng)))
        hold=data.batch("language",split="held",batch_size=32,rng=random.Random(991))
        bases={k:{"nearest": exact_scores(ps,[nearest(p,unique.values()) for p in ps]),
                  "first_only":exact_scores(ps,[Pipeline(p.start,p.operations[:1]).answer() for p in ps]),
                  "majority": exact_scores(ps,[Counter(p.answer() for p in unique.values()).most_common(1)[0][0]]*len(ps)),
                  "interpreter":exact_scores(ps,[p.answer() for p in ps])} for k,ps in panels.items()}
        train_digest=hashlib.sha256(b"".join(sorted(unique))).hexdigest()
        for mode in ("final","true","shuffle"):
            torch.manual_seed(seed)
            model=UnifiedSequence(width=32,memory=True)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            start=perf_counter()
            targets=0
            for fin,lang in batches:
                model.train()
                opt.zero_grad(set_to_none=True)
                f,s=losses(model,fin,mode)
                x,y,m=lang
                c=F.cross_entropy(model(x)[m],y[m])
                loss=f+.5*c+(.5 if mode!="final" else 0.)*s
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                targets+=int(fin[3].sum())
            elapsed=perf_counter()-start
            x,y,m=hold
            with torch.no_grad():
                code_bpb=float(F.cross_entropy(model(x)[m],y[m]))/math.log(2)
            row={"seed":seed,"mode":mode,"updates":a.steps,"parameters":sum(p.numel() for p in model.parameters()),
                 "examples":12*a.steps,"state_targets":12*a.steps if mode!="final" else 0,
                 "final_targets":targets,"code_targets":2*128*a.steps,"unique_train":len(unique),
                 "train_prompt_sha256":train_digest,"seconds":elapsed,"code_bpb":code_bpb,
                 "baselines":bases,"panels":{k:evaluate(model,ps) for k,ps in panels.items()}}
            path=a.out/f"seed{seed}_{mode}.npz"
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row["weight_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            result["rows"].append(row)
            result["actual_optimizer_updates"]=sum(r["updates"] for r in result["rows"])
            result["source_manifest"]=data.manifest()
            (a.out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
            print(seed,mode,round(elapsed,2),code_bpb,{k:(v["exact"],v["paired"],v["state_exact"]) for k,v in row["panels"].items()},flush=True)


if __name__=="__main__":
    main()
