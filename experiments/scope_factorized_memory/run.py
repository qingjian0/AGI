"""Learn lexical event and key embeddings; factorized scope readout (prior)."""
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.causal_computation import DecimalTransducer
from agi_ai.causal_quad import Quad, score
from experiments.scope_acceptance.fixtures import CAP, FAMILIES, SEEDS, build

OUT = Path(__file__).parent
TOK = re.compile(rb'[a-zA-Z_]+|[0-9]+|[^\s]|\n')
ROLES = ("other", "def", "decl", "call", "write", "value", "left", "right")
LABEL_PATTERNS = (
    (rb'(?m)^[ \t]*def ([a-z]+)\(\):$', (1,)),
    (rb'(?m)^[ \t]*nonlocal ([a-z]+)$', (2,)),
    (rb'(?m)^[ \t]*([a-z]+)\(\)$', (3,)),
    (rb'(?m)^[ \t]*([a-z]+) = ([0-9]+)$', (4,5)),
    (rb'(?m)^[ \t]*return ([a-z]+) - ([a-z]+)$', (6,7)),
)
TRAIN_SEEDS = (1823, 1831)
STEPS = 240
BATCH = 16
CHAR_WIDTH = 12
SIMILAR = .995


def lexical(prompt):
    """Generic externally supplied lexical run segmentation, not Python parsing."""
    words = list(TOK.finditer(prompt))
    if any(len(w.group()) > CHAR_WIDTH for w in words):
        raise ValueError("lexical run exceeds configured capacity")
    return words


def labels(prompt, words):
    """Offline supervised event roles only; never called during model inference."""
    spans = {}
    for pattern, tags in LABEL_PATTERNS:
        for m in re.finditer(pattern,prompt):
            for k, tag in enumerate(tags,1):
                spans[m.span(k)] = tag
    return [spans.get(w.span(),0) for w in words]


def batch(prompts, training=False):
    words = [lexical(p) for p in prompts]
    length = max(map(len,words))
    x = torch.zeros(len(words),length,CHAR_WIDTH,dtype=torch.long)
    mask = torch.zeros(len(words),length,dtype=torch.bool)
    y = torch.full((len(words),length),-100,dtype=torch.long)
    for i, ws in enumerate(words):
        mask[i,:len(ws)] = True
        for j,w in enumerate(ws):
            x[i,j,:len(w.group())] = torch.tensor([v+1 for v in w.group()])
        if training:
            y[i,:len(ws)] = torch.tensor(labels(prompts[i],ws))
    return x, mask, y, words


class FactorizedNet(nn.Module):
    """Token-only shared character geometry + context event classifier."""
    def __init__(self):
        super().__init__()
        self.char = nn.Embedding(257,8,padding_idx=0)
        self.name = nn.Linear(CHAR_WIDTH*8,32)
        self.local = nn.Sequential(nn.Conv1d(32,48,5,padding=2),nn.GELU(),
                                   nn.Conv1d(48,48,5,padding=2),nn.GELU())
        self.role = nn.Linear(48,len(ROLES))

    def forward(self,x,mask):
        raw = self.name(self.char(x).flatten(-2))
        key = F.normalize(raw,dim=-1)
        v = self.local((raw*mask[...,None]).transpose(1,2)).transpose(1,2)
        return self.role(v),key


def metric_loss(x,y,key):
    # Compare 24 randomly drawn token roles per sequence with equal/different
    # byte-run labels (offline character identity supervision, not a runtime rule).
    ids = torch.randint(y.shape[1],(len(x),24),device=x.device)
    rows = torch.arange(len(x),device=x.device)[:,None]
    w = x[rows,ids]
    v = key[rows,ids]
    role = y[rows,ids]
    equal = (w[:,:,None] == w[:,None,:]).all(-1)
    distinct = (~equal) & (role[:,:,None]>0) & (role[:,None,:]>0)
    sim = v@v.transpose(1,2)
    return (F.relu(sim-.5).square()*distinct).sum()/distinct.sum().clamp_min(1)


def choose(roles,key,words,mode):
    """Fixed composition over learned event types and learned-key geometry.

    A declaration belongs to the most recently observed predicted function
    definition. Calls activate its state via learned character similarity.
    Of each queried variable's writes, the last is selected iff its active
    nonlocal declaration matches; otherwise the previous write is selected.
    This explicitly supplies the restricted scope update law, not autonomous
    Python execution. No spelling equality, keywords or AST used here.
    """
    idx = lambda r: [i for i,v in enumerate(roles) if v == r]
    definitions, declarations, calls = idx(1),idx(2),idx(3)
    left,right = idx(6),idx(7)
    if len(left)!=1 or len(right)!=1 or not declarations:
        return None
    if mode == "first_decl":
        active = declarations[:1]
    elif mode == "last_write":
        active = []
    else:
        active = []
        for d in declarations:
            previous = [i for i in definitions if i<d]
            if previous and any(float(key[previous[-1]]@key[c])>=SIMILAR for c in calls):
                active.append(d)
        if len(active)!=1:
            return None
    output = []
    for q in left+right:
        writes = [i for i in idx(4) if i<q and float(key[i]@key[q])>=SIMILAR]
        last = mode=="last_write" or any(float(key[d]@key[q])>=SIMILAR for d in active)
        if len(writes)<(1 if last else 2):
            return None
        pos = writes[-1 if last else -2]
        candidates = [i for i in idx(5) if i>pos]
        if not candidates or any(pos<i<candidates[0] for i in idx(4)):
            return None
        value = words[candidates[0]].group()
        if not value.isdigit() or (len(value)>1 and value[0]==48):
            return None
        output.append(value)
    return tuple(output)


def harder(case):
    """Only generated fixtures: insert harmless pass after every def line."""
    def change(x):
        return re.sub(rb'(?m)^([ ]*)def ([a-z]+)\(\):$',lambda m:
                      m.group()+b'\n'+m.group(1)+b'    pass',x)
    prompts = tuple(change(p) for p in case.quad.prompts)
    for p,y in zip(prompts,case.quad.answers,strict=True):
        scope = {"__builtins__":{}}
        # Generated validated fixtures only, transformed by fixed literal pass.
        exec(compile(p,"<generated-pass-fixture>","exec"),scope,scope)  # noqa: S102
        assert str(scope["result"]).encode()+b"\n"==y
    return Quad(prompts,case.quad.answers),case.operands


def frozen():
    m=DecimalTransducer(True,True)
    path=OUT.parent/"causal_computation"/"1583_1_anchor.npz"
    with np.load(path) as weights:
        m.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
    return m.eval()


@torch.no_grad()
def eval_panel(net,cell,cases,mode):
    prompts=[p for q,_ in cases for p in q.prompts]
    pairs=[p for _,pairs_ in cases for p in pairs_]
    preds=[]
    for p in range(0,len(prompts),64):
        x,mask,_,ws=batch(prompts[p:p+64])
        roles,key=net(x,mask)
        for j,v in enumerate(ws):
            preds.append(choose(roles[j,:len(v)].argmax(-1).tolist(),key[j],v,mode))
    answers=cell.generate([b"" if p is None else b"a="+p[0]+b"\nb="+p[1]+b"\na-b => " for p in preds],limit=CAP)
    total=Counter()
    records=[]
    for i,(q,_) in enumerate(cases):
        k=i*4
        s=score(q,answers[k:k+4],max_bytes=CAP)
        pair_correct=[preds[j] is not None and tuple(map(int,preds[j]))==pairs[j] for j in range(k,k+4)]
        s["pair_correct"]=sum(pair_correct)
        s["pair_strict"]=int(all(pair_correct))
        s["valid_pair"]=sum(v is not None for v in preds[k:k+4])
        total.update(s)
        records.append({"outputs":[v.decode() for v in answers[k:k+4]],
                        "operands":[None if p is None else [v.decode() for v in p] for p in preds[k:k+4]],
                        "metrics":s})
    return {"prompts":len(prompts),"quads":len(cases),"metrics":dict(total),"records":records}


def raw(c):
    return c.quad,c.operands


def train(seed):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    traincases=[c for family in ("siblings","dispatch") for c in build(100000+seed,family,200,False)]
    prompts=[p for c in traincases for p in c.quad.prompts]
    model=FactorizedNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for step in range(STEPS):
        ids=rng.sample(range(len(prompts)),BATCH)
        x,mask,y,_=batch([prompts[i] for i in ids],True)
        logits,key=model(x,mask)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten())+.2*metric_loss(x,y,key)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1)%80==0:
            print(seed,step+1,float(loss.detach()),flush=True)
    path=OUT/f"{seed}.npz"
    np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    held={f:[raw(c) for s in SEEDS for c in build(s,f)] for f in FAMILIES}
    held["pass_ood"]=[harder(c) for s in SEEDS for f in FAMILIES for c in build(s,f,8)]
    assert not set(prompts).intersection(p for cs in held.values() for q,_ in cs for p in q.prompts)
    cell=frozen()
    model.eval()
    panels={}
    for f,cs in held.items():
        panels[f]={mode:eval_panel(model,cell,cs,mode) for mode in ("factorized","first_decl","last_write")}
        print(seed,f,{m:v["metrics"] for m,v in panels[f].items()},flush=True)
    return {"seed":seed,"params":sum(p.numel() for p in model.parameters()),"steps":STEPS,
            "exposures":STEPS*BATCH,"train_source_sha":hashlib.sha256(b"".join(prompts)).hexdigest(),
            "weight_sha":hashlib.sha256(path.read_bytes()).hexdigest(),"panels":panels}


def write_results(rows):
    blob=gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    (OUT/"evidence.json.gz").write_bytes(blob)
    summary=[{**{k:v for k,v in r.items() if k!="panels"},
              "panels":{n:{m:{k:v for k,v in a.items() if k!="records"} for m,a in p.items()}
                        for n,p in r["panels"].items()}} for r in rows]
    (OUT/"results.json").write_text(json.dumps({"sha256":hashlib.sha256(blob).hexdigest(),"rows":summary},indent=2)+"\n")


def main():
    torch.set_num_threads(1)
    rows=[]
    for seed in TRAIN_SEEDS:
        rows.append(train(seed))
        write_results(rows)


if __name__=="__main__":
    main()
