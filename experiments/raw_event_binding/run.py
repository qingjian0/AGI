"""Raw-byte learned event pooling versus direct per-byte causal attention."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).parent
NAMES = tuple(a+b for a in "abcdefgh" for b in "abcdefgh")
TRAIN = tuple(s for s in NAMES if sum(map(ord, s)) % 2 == 0)
HELD = tuple(s for s in NAMES if s not in TRAIN)


def episode(rng, names, count, fmt, counter=False):
    keys = rng.choice(names, size=min(count//2 + 1, len(names)), replace=False)
    writes = [(str(rng.choice(keys)), str(rng.integers(10, 100))) for _ in range(count)]
    # The final overwrite must change an earlier binding for paired evaluation.
    if counter:
        k, v = writes[0]
        new = str((int(v)-10+1) % 90+10)
        writes[-1] = (k, new)
    else:
        k = writes[int(rng.integers(len(writes)))][0]
    if fmt == 0:
        p = "".join(f"{a}={b};" for a,b in writes)+f"{k}?"
    elif fmt == 1:
        p = "".join(f"[{a}:{b}]" for a,b in writes)+f"?{k}:"
    else:
        p = "".join(f"{a} -> {b}\n" for a,b in writes)+f"get {k}:"
    ans = dict(writes)[k]+"\n"
    if not counter:
        return p.encode(), ans.encode()
    prior = writes[-1][1]
    changed = str((int(prior)-10+17) % 90+10)
    # Replace only the final value, preserving prompt length.
    pos = p.rfind(prior)
    assert pos >= 0
    p2 = p[:pos]+changed+p[pos+2:]
    return (p.encode(), ans.encode()), (p2.encode(), (changed+"\n").encode())


class EventMemory(nn.Module):
    def __init__(self, pooled):
        super().__init__()
        self.pooled = pooled
        d = 32
        self.emb = nn.Embedding(256, d)
        self.rnn = nn.GRU(d, d, batch_first=True)
        self.gate = nn.Linear(d, 1)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.q = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 256)

    def forward(self, ids, valid):
        h, _ = self.rnn(self.emb(ids))
        g = self.gate(h).squeeze(-1).sigmoid().clamp(.001, .999)
        t = h.shape[1]
        caus = torch.arange(t, device=h.device)[:, None] >= torch.arange(t, device=h.device)[None]
        allow = caus[None] & valid[:, None, :]
        if self.pooled:
            # Each byte has a learned soft event-reset hazard. Local event
            # representations are a differentiable causal renewal average.
            log_survival = torch.log1p(-g).cumsum(-1)
            log_w = log_survival[:, :, None] - log_survival[:, None, :] + g.log()[:, None, :]
            w = log_w.masked_fill(~allow, -1e9).softmax(-1)
            m = w.bmm(h)
        else:
            m = h
        score = self.q(h).bmm(self.key(m).transpose(1,2))/32**.5 + g.log()[:, None, :]
        read = score.masked_fill(~allow, -1e9).softmax(-1).bmm(self.value(m))
        return self.out(self.norm(h+read))


def batch(examples, supervised=True):
    seq = [p+a if supervised else p for p,a in examples]
    length = max(map(len,seq))
    x = torch.zeros(len(seq), length, dtype=torch.long)
    mask = torch.zeros_like(x,dtype=torch.bool)
    y = torch.full_like(x,-100)
    for i, ((p,a), raw) in enumerate(zip(examples,seq,strict=True)):
        x[i,:len(raw)] = torch.tensor(list(raw))
        mask[i,:len(raw)] = True
        if supervised:
            y[i,len(p)-1:len(raw)-1] = torch.tensor(list(a))
    return x,mask,y


@torch.no_grad()
def free(model, examples, cap=6):
    out = [b"" for _ in examples]
    for _ in range(cap):
        current = [(p+o,b"") for (p,_),o in zip(examples,out,strict=True)]
        x,m,_ = batch(current,False)
        pred = model(x,m)[torch.arange(len(x)),m.sum(1)-1].argmax(-1).tolist()
        out = [o if o.endswith(b"\n") else o+bytes([v]) for o,v in zip(out,pred,strict=True)]
        if all(o.endswith(b"\n") for o in out):
            break
    return out


def panels(seed):
    rng = np.random.default_rng(seed+10000)
    p = {}
    for key,names,count,fmt in (("same",TRAIN,5,0),("novel_names",HELD,5,0),
                                ("long",HELD,9,0),("new_format",HELD,5,2)):
        p[key] = [episode(rng,names,count,fmt) for _ in range(96)]
    p["counter"]=[item for _ in range(48)
                  for item in episode(rng,HELD,7,1,True)]
    return p


def run(seed, pooled, steps=400):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EventMemory(pooled)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    train_hash=hashlib.sha256()
    prompts=set()
    for step in range(steps):
        ex=[episode(rng,TRAIN,int(rng.integers(3,6)),int(rng.integers(2))) for _ in range(24)]
        for p,a in ex:
            train_hash.update(p+a)
            prompts.add(p)
        x,m,y=batch(ex)
        loss=F.cross_entropy(model(x,m).flatten(0,1),y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    results={}
    for name,ex in panels(seed).items():
        assert not ({p for p,_ in ex} & prompts)
        answers=[]
        for start in range(0,len(ex),24):
            answers.extend(free(model,ex[start:start+24]))
        exact=[o==a for o,(_,a) in zip(answers,ex,strict=True)]
        results[name]={"n":len(ex),"exact":sum(exact),"both":sum(exact[i] and exact[i+1]
                         for i in range(0,len(exact),2)) if name=="counter" else None,
                       "cases":[{"prompt":p.hex(),"answer":a.hex(),"prediction":o.hex()}
                                for (p,a),o in zip(ex,answers,strict=True)]}
    np.savez_compressed(OUT/f"{seed}_{int(pooled)}.npz",
                        **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    return {"seed":seed,"pooled":pooled,"steps":steps,
            "params":sum(p.numel() for p in model.parameters()),"training_examples":steps*24,
            "training_sha":train_hash.hexdigest(),"panels":results}


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[]
    for seed in (1301,1303):
        for pooled in (False,True):
            row=run(seed,pooled)
            rows.append(row)
            (OUT/"results.json").write_text(json.dumps(rows,separators=(",",":"))+"\n")
            print(seed,pooled,{k:(v["exact"],v["both"]) for k,v in row["panels"].items()},flush=True)
