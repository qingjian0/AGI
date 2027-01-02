"""Learn raw-byte binding using compressed slot state or commutative accumulation."""
import argparse
import hashlib
import json
import random
import string
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.causal_quad import Quad, score
from experiments.causal_dependency.run import build as arithmetic_build

OUT = Path(__file__).parent
SEEDS = (1511, 1517)
TRAIN_NAMES = tuple(string.ascii_lowercase[:16]) + tuple(
    a + b for a in "abcdefgh" for b in "abcdefgh"
)
HELD_NAMES = tuple(a + b + c for a in "qrstuv" for b in "wxyz" for c in "mnop")
SLOTS = 16
WIDTH = 40


class SlotMemory(nn.Module):
    """A causal local byte encoder, learned writes, compressed key/value slots."""
    def __init__(self, recurrent):
        super().__init__()
        self.recurrent = recurrent
        d = WIDTH
        self.emb = nn.Embedding(256, d)
        self.conv = nn.Conv1d(d, d, 9)
        self.rnn = nn.GRU(d, d, batch_first=True)
        self.address = nn.Linear(d, SLOTS)
        self.hazard = nn.Linear(d, 1)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.query = nn.Linear(d, 2*d)
        self.decoder = nn.GRUCell(3*d, d)
        self.out = nn.Linear(d, 256)

    def state(self, ids, valid):
        e = self.emb(ids).transpose(1, 2)
        # No supplied assignment boundaries; local features use only causal bytes.
        local = self.conv(F.pad(e, (8, 0))).transpose(1, 2).tanh()
        h, _ = self.rnn(local)
        gate = self.address(local).softmax(-1) * self.hazard(local).sigmoid()
        gate = gate * valid[:, :, None]
        if self.recurrent:
            # m_t = (1-g_t)m_(t-1)+g_t v_t, independently for each slot.
            # Final-state exact scan by survival weights (no time-step loop).
            log_keep = torch.log1p(-gate.clamp(max=.999999))
            suffix = log_keep.flip(1).cumsum(1).flip(1) - log_keep
            weights = gate * suffix.exp()
        else:
            # Same learned inputs and storage, no overwrite: all writes mix.
            weights = gate / gate.sum(1, keepdim=True).clamp_min(1.)
        slots = weights.transpose(1,2).bmm(torch.cat((self.key(local), self.value(local)), -1))
        k, v = slots.chunk(2, -1)
        query = h[torch.arange(len(ids)), valid.sum(1)-1]
        return query, k, v

    def step(self, token, hidden, k, v):
        q = self.query(hidden).reshape(len(hidden),2,WIDTH)
        read = (q.bmm(k.transpose(1,2))/WIDTH**.5).softmax(-1).bmm(v)
        hidden = self.decoder(torch.cat((self.emb(token),read.flatten(1)), -1),hidden)
        return self.out(hidden), hidden

    def forward(self, x, valid, targets):
        h,k,v = self.state(x,valid)
        logits=[]
        token=torch.zeros(len(x),dtype=torch.long,device=x.device)
        for j in range(targets.shape[1]):
            output,h = self.step(token,h,k,v)
            logits.append(output)
            token=targets[:,j].clamp_min(0)
        return torch.stack(logits,1)

    @torch.no_grad()
    def free(self, prompts, cap=16):
        x,m,_=pack([(p,b"") for p in prompts])
        h,k,v=self.state(x,m)
        token=torch.zeros(len(x),dtype=torch.long,device=x.device)
        outputs=[b"" for _ in prompts]
        for _ in range(cap):
            logit,h=self.step(token,h,k,v)
            token=logit.argmax(-1)
            outputs=[o if o.endswith(b"\n") else o+bytes([t])
                     for o,t in zip(outputs,token.tolist(),strict=True)]
            if all(o.endswith(b"\n") for o in outputs):
                break
        return outputs


def pack(examples):
    n=len(examples)
    x=torch.zeros(n,max(len(p) for p,_ in examples),dtype=torch.long)
    valid=torch.zeros_like(x,dtype=torch.bool)
    y=torch.full((n,max(len(a) for _,a in examples)), -100, dtype=torch.long)
    for i,(p,a) in enumerate(examples):
        x[i,:len(p)]=torch.tensor(list(p))
        valid[i,:len(p)]=True
        if a:
            y[i,:len(a)]=torch.tensor(list(a))
    return x,valid,y


def render(names, values, order, stale, expression, fmt=0):
    def line(i,v):
        if fmt==0:
            return f"{names[i]} = {v}\n"
        return f"{names[i]}={v};"
    assignment="".join(line(i,stale[i]) for i in order if i in stale)
    assignment+="".join(line(i,values[i]) for i in order)
    # Canonical restricted CPython semantics, no parser output enters network.
    namespace={}
    exec(compile(assignment,"<generated assignment>","exec"),{"__builtins__":{}},namespace)  # noqa: S102
    answer=eval(compile(expression,"<generated expression>","eval"),{"__builtins__":{}},namespace)
    return (assignment+expression+" => ").encode(),(str(answer)+"\n").encode()


def sample(rng):
    size=rng.randrange(3,7)
    names=rng.sample(TRAIN_NAMES,size)
    values=rng.sample(range(11,100),size)
    order=rng.sample(range(size),size)
    stale={i:rng.randrange(11,100) for i in order if rng.random()<.35}
    a,b=rng.sample(names,2)
    # Direct binding and real arithmetic share the complete model and decoder.
    typ=rng.choices(("copy","sub","add","square_add"),weights=(5,2,2,1))[0]
    expression={"copy":a,"sub":a+"-"+b,"add":a+"+"+b,
                "square_add":a+"*"+a+"+"+b}[typ]
    return render(names,values,order,stale,expression,rng.randrange(2))


def retrieval_quads(seed,panel,count,*, names_override=None):
    rng=random.Random(seed)
    quads=[]
    keys=names_override if names_override is not None else (TRAIN_NAMES if panel=="seen" else HELD_NAMES)
    size=8 if panel=="long" else 4
    while len(quads)<count:
        names=rng.sample(keys,size)
        values=rng.sample(range(11,100),size)
        order=rng.sample(range(size),size)
        stale={i:rng.randrange(11,100) for i in (range(size) if panel=="overwritten" else ())}
        prompt,answer=[],[]
        for c,n in ((0,0),(1,0),(0,1),(1,1)):
            v=values.copy()
            if c:
                v[0],v[1]=v[1],v[0]
            if n:
                v[2],v[3]=v[3],v[2]
            p,a=render(names,v,order,stale,names[0],0)
            prompt.append(p)
            answer.append(a)
        quads.append(Quad(tuple(prompt),tuple(answer)))
    return quads


def panel_set():
    out={}
    for seed in (1531,1543):
        for panel in ("seen","renamed","overwritten","long"):
            out[f"binding_{panel}_{seed}"]=retrieval_quads(seed,panel,12)
        for family in ("sub","square_add"):
            for panel in ("short","renamed","overwritten"):
                out[f"noncopy_{family}_{panel}_{seed}"]=arithmetic_build(seed,family,panel,8)
    return out


def run(seed,recurrent,steps,panels):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    model=SlotMemory(recurrent)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    history=[]
    digest=hashlib.sha256()
    seen=set()
    for step in range(steps):
        ex=[sample(rng) for _ in range(32)]
        for p,a in ex:
            seen.add(p)
            digest.update(p+a)
        x,m,y=pack(ex)
        loss=F.cross_entropy(model(x,m,y).flatten(0,1),y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step % 100==99 or step+1==steps:
            history.append(float(loss.detach()))
            print(seed,recurrent,step+1,history[-1],flush=True)
    model.eval()
    result={}
    for name,quads in panels.items():
        assert not seen.intersection(p for q in quads for p in q.prompts)
        prompts=[p for q in quads for p in q.prompts]
        outputs=[]
        for i in range(0,len(prompts),32):
            outputs.extend(model.free(prompts[i:i+32]))
        records=[dict(prompts=[p.hex() for p in q.prompts],
                      references=[a.hex() for a in q.answers],
                      outputs=[o.hex() for o in outputs[i*4:i*4+4]],
                      **score(q,outputs[i*4:i*4+4])) for i,q in enumerate(quads)]
        result[name]=records
    path=OUT/f"{seed}_{int(recurrent)}.npz"
    np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    reloaded=SlotMemory(recurrent)
    with np.load(path,allow_pickle=False) as w:
        reloaded.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
    test_prompts=[p for q in panels[next(iter(panels))] for p in q.prompts]
    assert model.free(test_prompts)==reloaded.free(test_prompts)
    groups={kind: [r for key,rs in result.items() if key.startswith(kind) for r in rs]
            for kind in ("binding_seen","binding_renamed","binding_overwritten","binding_long",
                         "noncopy_sub","noncopy_square_add")}
    print(seed,recurrent,{k:(sum(r["exact"] for r in v),sum(r["strict"] for r in v),len(v))
                          for k,v in groups.items()},flush=True)
    return {"seed": seed,"recurrent": recurrent,"updates": steps,"exposures": steps*32,
                "parameters": sum(p.numel() for p in model.parameters()),"persistent_slot_bytes": SLOTS*WIDTH*2*4,
                "train_sha256": digest.hexdigest(),"final_loss": history,"panels": result,
                "checkpoint": path.name,"checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=400)
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=ap.parse_args()
    torch.set_num_threads(1)
    panels=panel_set()
    rows=[]
    for seed in args.seeds:
        for recurrent in (False,True):
            rows.append(run(seed,recurrent,args.steps,panels))
            (OUT/"results.json").write_text(json.dumps(rows,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
