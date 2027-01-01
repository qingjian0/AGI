"""Learn complete function-name generation from real documentation registry."""
import argparse
import hashlib
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.grounded_reading import (
    TRAIN,
    LexicalGrounder,
    encode,
    load_notes,
    pair,
    panel,
    panel_digest,
    source_manifest,
)
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import evaluate, score

BUDGET = 32


def loss(model, examples, scrambled=False):
    x, y, valid, target = encode(examples, scrambled=scrambled)
    logits = model(x, valid)
    values = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)
    return values, target


@torch.no_grad()
def free(model, examples, *, scrambled=False):
    ps = [r.scrambled if scrambled else r.prompt for r in examples]
    lengths = torch.tensor([len(p) for p in ps])
    x = torch.zeros((len(ps), int(lengths.max())), dtype=torch.long)
    valid = torch.arange(x.shape[1])[None] < lengths[:,None]
    for i, p in enumerate(ps):
        x[i,:len(p)] = torch.tensor(list(p))
    logits, state = model.advance(x, mask=valid)
    guess = logits[torch.arange(len(ps)), lengths-1].argmax(-1)
    out = [bytearray() for _ in ps]
    done = torch.zeros(len(ps), dtype=torch.bool)
    # Fixed generation limit; never use target identifier length or bytes.
    for _ in range(BUDGET):
        for i, val in enumerate(guess.tolist()):
            if not done[i]:
                out[i].append(val)
        done |= guess == 10
        if done.all():
            break
        logits, state = model.advance(guess[:,None], state, (~done)[:,None])
        guess = logits[:,0].argmax(-1)
    return [bytes(s) for s in out]


def count(correct):
    return {"n":len(correct),"exact":sum(correct),
            "paired":sum(all(correct[i:i+2]) for i in range(0,len(correct),2)),
            "pairs":len(correct)//2}


@torch.no_grad()
def assess(model, pairs, lexical, *, scrambled=False):
    model.eval()
    ex = [r for g in pairs for r in g]
    other = [replace(r, answer=ex[i^1].answer) for i, r in enumerate(ex)]
    generated, rank, total_loss, total_bytes = [], [], 0., 0
    for i in range(0,len(ex),12):
        batch = ex[i:i+12]
        pred = free(model,batch,scrambled=scrambled)
        v,m = loss(model,batch,scrambled)
        vv,mm = loss(model,other[i:i+12],scrambled)
        avg = (v*m).sum(1)/m.sum(1)
        alt = (vv*mm).sum(1)/mm.sum(1)
        generated.extend(pred)
        rank.extend((avg < alt).tolist())  # ties are failures; mean byte rank diagnostic
        total_loss += float((v*m).sum())
        total_bytes += int(m.sum())
    model.train()
    return {
        "free": count([a == b.answer for a,b in zip(generated,ex,strict=True)]),
        "mean_byte_rank":count(rank),
        "bpb":total_loss/max(1,total_bytes)/math.log(2),
        "lexical":count([lexical.guess(r)==r.answer for r in ex]),
        "registry_first":count([(r.registry_names[0]+"\n").encode()==r.answer for r in ex]),
        "generated_examples": [{"expected":e.answer.decode(), "got":g.decode("utf8","replace")}
                               for e,g in zip(ex[:12],generated[:12],strict=True)],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--seeds",type=int,nargs="+",default=[293,307])
    p.add_argument("--out",type=Path,default=Path(__file__).parent)
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    checkpoint=Path(__file__).parent.parent/"unified_sequence"/"delta_joint.npz"
    notes=load_notes()
    train_sources={v[0] for v in TRAIN}
    lexical=LexicalGrounder([n for n in notes.values() if n.source in train_sources])
    # Training queries use paraphrase variant 0. Seen-family held queries use
    # different authored paraphrases, and held source families are unseen.
    seen=panel(notes,"train",9423,8,variant=1)
    held=panel(notes,"held",9427,12,variant=None)
    forbidden={r.prompt for g in seen+held for r in g}
    data=SequenceData(seed=9431,context=128)
    old={task:data.batch(task,split="held",batch_size=48,rng=random.Random(9433+i))
         for i,task in enumerate(("language","memory","correction","semantic"))}
    result={"source_manifest":source_manifest(notes),"old_code_manifest":data.manifest(),
            "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "steps_per_arm":args.steps,"paired_data_seeds":args.seeds,
            "held_digest":panel_digest(held),"seen_digest":panel_digest(seen),
            "generation_budget_bytes":BUDGET,"rows":[]}
    for seed in args.seeds:
        rng=random.Random(seed)
        batches=[]
        rehearsal=[]
        used=set(forbidden)
        new_seen=0
        for step in range(args.steps):
            batch=[]
            for _ in range(4):
                while True:
                    ex=pair(notes,rng.choice(TRAIN),rng,variant=0)
                    if not any(r.prompt in used for r in ex):
                        used.update(r.prompt for r in ex)
                        batch.extend(ex)
                        new_seen += 2
                        break
            batches.append(batch)
            rehearsal.append((data.batch("language",batch_size=8,rng=rng),
                              data.batch("memory" if step%2==0 else "correction",
                                         batch_size=8,rng=rng)))
        for arm in ("ordered","scrambled"):
            model=UnifiedSequence(width=32,memory=True)
            with np.load(checkpoint) as w:
                model.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
            if "initial" not in result:
                result["initial"]={"held":assess(model,held,lexical),
                                   "seen":assess(model,seen,lexical),"old":evaluate(model,old)}
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            counts={"reading_output_bytes":0,"code_output_bytes":0,"memory_correction_bytes":0,
                    "reading_observed_bytes":0}
            start=perf_counter()
            for step,b in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                v,m=loss(model,b,arm=="scrambled")
                reading=v[m].mean()
                code,cognitive=(score(model,d)[0] for d in rehearsal[step])
                total=(reading+code+cognitive)/3
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                counts["reading_output_bytes"]+=int(m.sum())
                counts["reading_observed_bytes"]+=sum(len(e.prompt)+len(e.answer)-1 for e in b)
                counts["code_output_bytes"]+=int(rehearsal[step][0][2].sum())
                counts["memory_correction_bytes"]+=int(rehearsal[step][1][2].sum())
            row={"seed":seed,"arm":arm,"steps":args.steps,
                 "unique_training_prompts":new_seen,
                 "parameters":sum(p.numel() for p in model.parameters()),
                 "train_seconds":perf_counter()-start,
                 "counts":counts,"last_loss":float(total.detach()),
                 "held":assess(model,held,lexical),"seen":assess(model,seen,lexical),
                 "held_scrambled":assess(model,held,lexical,scrambled=True),
                 "old":evaluate(model,old)}
            if seed==args.seeds[0]:
                out=args.out/(arm+".npz")
                np.savez_compressed(out,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
                restored=UnifiedSequence(width=32,memory=True)
                with np.load(out) as w:
                    restored.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
                assert assess(restored,held,lexical)==row["held"]
                row["weight_sha256"]=hashlib.sha256(out.read_bytes()).hexdigest()
            result["rows"].append(row)
            print(seed,arm,row["held"]["free"],row["seen"]["free"],row["held"]["mean_byte_rank"],
                  row["old"]["language"]["bpb"],flush=True)
            (args.out/"results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
