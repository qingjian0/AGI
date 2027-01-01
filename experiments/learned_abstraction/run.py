"""Support-conditioned raw byte transfer: supervised contrast on operation families."""
import argparse
import hashlib
import json
import math
import operator
import random
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.independent_semantics import _greedy, _score_batch
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence

OPS = (operator.add, operator.sub, operator.mul, operator.xor, operator.or_, operator.and_)
TRAIN = (0, 1, 2, 3)
HOLD = ((0, 2), (2, 0), (1, 3), (3, 1))
TRAIN_PAIRS = tuple(p for p in permutations(TRAIN, 2) if p not in HOLD)


def format_demo(alias, x, y, z, style):
    if style == 0:
        return f"{alias}({x},{y})={z};"
    if style == 1:
        return f"{x} {alias} {y}:{z};"
    return f"[{alias}|{x}|{y}]=>{z};"


def format_query(a, b, x, y, z, style):
    if style == 0:
        return f"{b}({a}({x},{y}),{z})="
    if style == 1:
        return f"({x} {a} {y}) {b} {z}:"
    return f"[{b}|[{a}|{x}|{y}]|{z}]=>"


@dataclass(frozen=True)
class Case:
    prompt: bytes
    answer: bytes
    demos: tuple
    value: tuple
    ops: tuple


def sample_pair(rng, split):
    if split == "train" or split == "seen":
        pair = rng.choice(TRAIN_PAIRS)
        style = rng.randrange(2)
    elif split == "composition":
        pair = rng.choice(HOLD)
        style = rng.randrange(2)
    elif split == "syntax":
        pair = rng.choice(HOLD)
        style = 2
    elif split == "new_family":
        pair = (4, 5)
        style = rng.randrange(2)
    else:
        raise ValueError(split)
    while True:
        x, y, z = (rng.randrange(1, 10) for _ in range(3))
        f, g = (OPS[i] for i in pair)
        answers = g(f(x, y), z), f(g(x, y), z)
        if answers[0] != answers[1] and x != y:
            break
    a, b = rng.sample("abcdefghijklmnopqrstuvw", 2)
    # Aliases are randomized per episode and do not encode operator identity.
    args = rng.sample([(i, j) for i in range(1, 10) for j in range(1, 10)
                       if (i, j) != (x, y)], 6)
    demos = tuple((alias, i, j, OPS[op](i, j)) for alias, op, seq in
                  ((a, pair[0], args[:3]), (b, pair[1], args[3:])) for i, j in seq)
    prefix = "".join(format_demo(*d, style) for d in demos)
    return tuple(Case((prefix+format_query(*order, x, y, z, style)).encode(),
                      f"{ans}\n".encode(), demos, (x,y,z), op_order)
                 for order, ans, op_order in
                 (((a,b), answers[0], pair), ((b,a), answers[1], pair[::-1])))


def panel(seed, split, n, forbidden):
    rng = random.Random(seed)
    pairs = []
    while len(pairs) < n:
        p = sample_pair(rng, split)
        if any(c.prompt in forbidden for c in p):
            continue
        forbidden.update(c.prompt for c in p)
        pairs.append(p)
    return pairs


def pack(prompts, answers=None):
    seq = [p+a if answers is not None else p
           for p, a in zip(prompts, answers or [b""]*len(prompts), strict=True)]
    length = [len(s)-(answers is not None) for s in seq]
    ids = torch.zeros((len(seq), max(length)), dtype=torch.long)
    y = torch.zeros_like(ids)
    obs = torch.zeros_like(ids, dtype=torch.bool)
    mask = obs.clone()
    for i, (s,n,p) in enumerate(zip(seq,length,prompts,strict=True)):
        ids[i,:n] = torch.tensor(list(s[:n]))
        obs[i,:n] = True
        if answers is not None:
            y[i,:n] = torch.tensor(list(s[1:]))
            mask[i,len(p)-1:n] = True
    return ids,y,obs,mask


def abstraction_batch(rng):
    rows, labels = [], []
    for op in TRAIN:
        for style in (0, 1):
            alias = rng.choice("abcdefghjkmnpqrstuvw")
            args = rng.sample([(i,j) for i in range(1,10) for j in range(1,10)], 3)
            rows.append("".join(format_demo(alias,i,j,OPS[op](i,j),style)
                                for i,j in args).encode())
            labels.append(op)
    return pack(rows), torch.tensor(labels)


def contrast(model, batch, labels):
    ids, _, obs, _ = batch
    captured = []
    hook = model.decoder.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        model(ids, mask=obs)
    finally:
        hook.remove()
    # Input to the normal decoder, not a separately trained task head.
    h = captured[0][torch.arange(len(ids)), obs.sum(1)-1]
    h = F.normalize(h, dim=-1)
    logits = h @ h.T / .15
    diagonal = torch.eye(len(h), dtype=torch.bool)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    return -(logits.masked_fill(~positive, 0).sum(1)/positive.sum(1)
             - logits.masked_fill(diagonal, -torch.inf).logsumexp(1)).mean()


def loss(model,batch):
    x,y,o,m = batch
    return F.cross_entropy(model(x,mask=o)[m],y[m])


def metrics(guesses, rows):
    hits = [g == c.answer for g,c in zip(guesses,rows,strict=True)]
    return {"exact":sum(hits), "pairs":sum(a and b for a,b in zip(hits[::2],hits[1::2])),
            "n":len(rows)}


def baseline(pair):
    # Same visible support plus explicit role order for comparison. Identify only
    # among six allowed laws; candidate library is a strong additional prior.
    groups = list(dict.fromkeys(a for a,*_ in pair[0].demos))
    sets = [[f for f in OPS if all(f(i,j)==v for a,i,j,v in pair[0].demos if a==alias)]
            for alias in groups]
    predictions, nearest = [], []
    x,y,z = pair[0].value
    for j,case in enumerate(pair):
        first,second = (0,1) if j==0 else (1,0)
        poss = {g(f(x,y),z) for f in sets[first] for g in sets[second]}
        predictions.append(f"{next(iter(poss))}\n".encode() if len(poss)==1 else b"")
        def close(alias,u,v,demos=case.demos):
            rows = [(abs(i-u)+abs(k-v),p) for a,i,k,p in demos if a==alias]
            return min(rows)[1]
        nearest.append(f"{close(groups[second],close(groups[first],x,y),z)}\n".encode())
    return predictions,nearest


@torch.no_grad()
def evaluate(model, pairs):
    rows = [c for p in pairs for c in p]
    guesses, log, count, strict_rank = [],0.,0,0
    for i in range(0,len(rows),16):
        r = rows[i:i+16]
        prompts, answers = [c.prompt for c in r], [c.answer for c in r]
        guesses.extend(_greedy(model,prompts,limit=8))
        sums, ns = _score_batch(model,prompts,answers)
        fs, fn = _score_batch(model,prompts,[r[j^1].answer for j in range(len(r))])
        hits = [a/n<b/m for a,n,b,m in zip(sums,ns,fs,fn,strict=True)]
        strict_rank += sum(a and b for a,b in zip(hits[::2],hits[1::2]))
        log += sum(sums)
        count += sum(ns)
    bp,nn = [],[]
    for p in pairs:
        a,b = baseline(p)
        bp.extend(a)
        nn.extend(b)
    return {**metrics(guesses,rows),"strict_rank_pairs":strict_rank,"bpb":log/count/math.log(2),
            "outputs":[g.hex() for g in guesses],"answers":[c.answer.hex() for c in rows],
            "library":metrics(bp,rows),"nearest_demo":metrics(nn,rows)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=180)
    p.add_argument("--seeds",nargs="+",type=int,default=[311,313])
    p.add_argument("--out",type=Path,default=Path(__file__).parent)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    forbidden=set()
    panels={s:panel(7123+i,s,24,forbidden) for i,s in
            enumerate(("seen","composition","syntax","new_family"))}
    results=[]
    for seed in args.seeds:
        data=SequenceData(seed)
        rng=random.Random(seed)
        samples=[]
        unique=set(forbidden)
        for _ in range(args.steps):
            pairs=panel(rng.randrange(2**31),"train",4,unique)
            rows=[c for p in pairs for c in p]
            samples.append((pack([c.prompt for c in rows],[c.answer for c in rows]),
                            abstraction_batch(rng),data.batch("language",batch_size=4)))
        hold=data.batch("language",split="held",batch_size=32)
        for weight in (0.,.2):
            torch.manual_seed(seed)
            model=UnifiedSequence(width=32,memory=True)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            start=perf_counter()
            curve=[]
            for i,(fin,(aux,lab),lang) in enumerate(samples):
                opt.zero_grad(set_to_none=True)
                lf=loss(model,fin)
                lc=F.cross_entropy(model(lang[0])[lang[2]],lang[1][lang[2]])
                la=contrast(model,aux,lab)
                obj=.5*(lf+lc)+weight*la
                obj.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if (i+1)%30==0 or i+1==args.steps:
                    curve.append([i+1,float(lf.detach()),float(lc.detach()),float(la.detach())])
            elapsed=perf_counter()-start
            model.eval()
            with torch.no_grad():
                row={"seed":seed,"contrast_weight":weight,"steps":args.steps,
                     "parameters":sum(p.numel() for p in model.parameters()),
                     "answer_examples":args.steps*8,"support_aux_forward_examples":args.steps*8,
                     "code_target_bytes":args.steps*4*128,
                     "seconds":elapsed,"curve":curve,
                     "held_code_bpb":float(F.cross_entropy(model(hold[0])[hold[2]],hold[1][hold[2]]))/math.log(2),
                     "panels":{k:evaluate(model,v) for k,v in panels.items()}}
            path=args.out/f"weights_{seed}_{weight}.npz"
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row["weights_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            results.append(row)
            (args.out/"results.json").write_text(json.dumps({
                "actual_optimizer_updates":sum(v["steps"] for v in results),
                "scope":"actual CPython operators with generated alias demonstrations; extra operation identity supervision in auxiliary; not open world semantic discovery",
                "manifest":data.manifest(),"rows":results},indent=2)+"\n")
            print(seed,weight,round(elapsed,2),row["held_code_bpb"],
                  {k:(v["exact"],v["pairs"],v["strict_rank_pairs"]) for k,v in row["panels"].items()},flush=True)


if __name__=="__main__":
    main()
