"""Learn local action choice; supplied program graph and generic stack machine."""
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.causal_computation import DecimalTransducer
from agi_ai.causal_quad import Quad, score

OUT = Path(__file__).parent
SEEDS = (19231, 19237, 19241)
CALL, TAIL, BRANCH, QUERY = range(4)
PUSH, JUMP, NEXT, POP, HALT = range(5)
STEPS = 250
BATCH = 64


class Controller(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 5))

    def forward(self, x):
        x = x.clone()
        if self.mode == "nostack":
            x[:, 6:] = .5
        elif self.mode == "noflag":
            x[:, 4:6] = .5
        return self.net(x)


def feature(op, flag, stack):
    return [float(op == k) for k in range(4)] + [
        float(not flag), float(flag), float(not stack), float(bool(stack))]


def expert(op, flag, stack):
    return {CALL:PUSH, TAIL:JUMP, BRANCH:JUMP if flag else NEXT,
            QUERY:POP if stack else HALT}[op]


def simulate(code, flag, choose=None):
    pc, stack, trace = 0, [], []
    for _ in range(8*len(code)):
        if not 0 <= pc < len(code):
            break
        op, operand = code[pc]
        x = feature(op, flag, stack)
        action = expert(op, flag, stack) if choose is None else choose(x)
        trace.append((x, action))
        # Actions are interpreted generically, and invalid event/action
        # combinations reject rather than quietly using the correct action.
        if action == PUSH and op == CALL:
            stack.append(pc+1)
            pc = operand
        elif action == JUMP and op in (TAIL, BRANCH):
            pc = operand
        elif action == NEXT and op == BRANCH:
            pc += 1
        elif action == POP and op == QUERY and stack:
            pc = stack.pop()
        elif action == HALT and op == QUERY:
            return operand, trace
        else:
            break
    return None, trace


def program(depth, pairs):
    # F_i = discarded ordinary call D_i, then tail-call F_(i+1).
    # D_i optionally calls another decoy then returns an unused query.
    # Last F selects either active query. Graph addresses given explicitly.
    code = []
    fs = [2*i for i in range(depth)]
    branch = 2*depth
    decoy = branch+3
    for i in range(depth):
        code += [(CALL, decoy+2*i), (TAIL, fs[i+1] if i+1<depth else branch)]
    code += [(BRANCH, branch+2), (QUERY, pairs[0]), (QUERY,pairs[1])]
    for i in range(depth):
        code += [(CALL, decoy+2*i+2) if i+1<depth else (BRANCH,decoy+2*i+1),
                 (QUERY,pairs[2+i])]
    return code


def source(depth,pairs,flag,noise):
    # Generated-only functions with a fixed grammar, no eval of supplied text.
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    names = ["f"+alphabet[i//26]+alphabet[i%26] for i in range(depth+1)]
    ds = ["d"+alphabet[i//26]+alphabet[i%26] for i in range(depth)]
    lines = [f"flag = {bool(flag)}", f"unusedflag = {not bool(flag)}",
             f"noise = {noise[0]}", f"spare = {noise[1]}"]
    for i in range(depth):
        lines.extend([f"def {names[i]}():", f"    {ds[i]}()", f"    return {names[i+1]}()"])
    q0,q1 = pairs[:2]
    lines.extend([f"def {names[-1]}():", "    if flag:",
                  f"        return {q1[0]} - {q1[1]}", f"    return {q0[0]} - {q0[1]}"])
    for i in range(depth):
        lines.append(f"def {ds[i]}():")
        if i+1<depth:
            lines.append(f"    {ds[i+1]}()")
        a,b=pairs[i+2]
        lines.append(f"    return {a} - {b}")
    lines.append(f"result = {names[0]}()")
    return ("\n".join(lines)+"\n").encode()


def build(seed, depth, count=32):
    rng=random.Random(seed+depth*1000)
    records=[]
    while len(records)<count:
        digits=rng.sample("123456789",4)
        def num(digits=digits):
            return int("".join(rng.choices(digits,k=5)))
        pairs=[(num(),num()) for _ in range(depth+2)]
        noise=[num(),num()]
        if noise[0]==noise[1]:
            continue
        a,b=[str(x-y).encode()+b"\n" for x,y in pairs[:2]]
        if a==b or any(not (set(y)&set(b"0123456789")-set("".join(digits).encode())) for y in (a,b)):
            continue
        code=program(depth,pairs)
        prompts,answers,flags=[],[],[]
        for causal,nuisance in ((0,0),(1,0),(0,1),(1,1)):
            p=source(depth,pairs,causal,noise[::-1] if nuisance else noise)
            ns={"__builtins__":{}}
            # Only our fixed, validated, generated source executed.
            exec(compile(p,"<generated>","exec"),ns,ns)  # noqa: S102
            y=str(ns["result"]).encode()+b"\n"
            pair,_=simulate(code,causal)
            assert y==str(pair[0]-pair[1]).encode()+b"\n"
            prompts.append(p)
            answers.append(y)
            flags.append(causal)
        records.append((Quad(tuple(prompts),tuple(answers)),code,flags))
    return records


def train_data(seed):
    # Training only on shallow programs, trajectory supervision from expert
    # generated event graph. No held data or labels.
    xs,ys=[],[]
    for depth in (1,2):
        for _,code,flags in build(seed,depth,24):
            for flag in flags:
                _,trace=simulate(code,flag)
                for x,y in trace:
                    xs.append(x)
                    ys.append(y)
    return torch.tensor(xs),torch.tensor(ys)


def frozen():
    m=DecimalTransducer(True,True)
    with np.load(OUT.parent/"causal_computation"/"1583_1_anchor.npz") as data:
        m.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return m.eval()


def flat(pair):
    return b"" if pair is None else f"a={pair[0]}\nb={pair[1]}\na-b => ".encode()


@torch.no_grad()
def evaluate(model, cell, cases):
    # Cache only model predictions for finite feature states (not answers).
    lut={}
    for op in range(4):
        for flag in (False,True):
            for stack in (False,True):
                x=feature(op,flag,stack)
                lut[tuple(x)]=int(model(torch.tensor([x])).argmax()) if model else expert(op,flag,stack)
    pairs=[simulate(code,flag,lambda x:lut[tuple(x)])[0]
           for _,code,flags in cases for flag in flags]
    outputs=cell.generate([flat(p) for p in pairs],limit=16)
    stats=[score(q,outputs[i*4:i*4+4]) for i,(q,_,_) in enumerate(cases)]
    return {"exact":sum(s["exact"] for s in stats),"strict":sum(s["strict"] for s in stats),
            "calls":len(outputs),"pairs":pairs,"outputs":[x.decode() for x in outputs]}


def main():
    torch.set_num_threads(1)
    held={str(d):[c for s in (19301,19303,19309) for c in build(s,d)]
          for d in (1,4,8,16)}
    cell=frozen()
    rows=[]
    oracle={d:evaluate(None,cell,c) for d,c in held.items()}
    for seed in SEEDS:
        x,y=train_data(seed)
        rng=torch.Generator().manual_seed(seed)
        batches=[torch.randint(len(x),(BATCH,),generator=rng) for _ in range(STEPS)]
        for mode in ("nostack","noflag","full"):
            torch.manual_seed(seed)
            model=Controller(mode)
            opt=torch.optim.AdamW(model.parameters(),lr=.02)
            for ids in batches:
                loss=F.cross_entropy(model(x[ids]),y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
            path=OUT/f"{seed}_{mode}.npz"
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            panels={d:evaluate(model,cell,c) for d,c in held.items()}
            row={"seed":seed,"mode":mode,"updates":STEPS,"params":sum(p.numel() for p in model.parameters()),
                 "trace_rows":len(x),"loss":float(loss.detach()),"weight_sha":hashlib.sha256(path.read_bytes()).hexdigest(),
                 "panels":panels}
            rows.append(row)
            print(seed,mode,[(d,v["exact"],v["strict"]) for d,v in panels.items()],flush=True)
    evidence=gzip.compress(json.dumps({"oracle":oracle,"rows":rows},separators=(",",":")).encode(),mtime=0)
    (OUT/"evidence.json.gz").write_bytes(evidence)
    for run in [oracle]+[r["panels"] for r in rows]:
        for panel in run.values():
            panel.pop("pairs")
            panel.pop("outputs")
    (OUT/"results.json").write_text(json.dumps({"oracle":oracle,"rows":rows,
        "evidence_sha256":hashlib.sha256(evidence).hexdigest()},indent=2)+"\n")


if __name__=="__main__":
    main()
