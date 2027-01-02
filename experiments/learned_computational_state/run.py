"""Learn byte-to-byte arithmetic with recurrent attention-location state.

Only raw prompt and generated prefix reach the model; CPython evaluates labels.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).parent
PAD = 256


class ByteExecutor(nn.Module):
    def __init__(self, location=True):
        super().__init__()
        self.location = location
        self.embedding = nn.Embedding(257, 32)
        self.encoder = nn.GRU(32, 32, batch_first=True, bidirectional=True)
        self.key = nn.Linear(64, 48)
        self.initial = nn.Linear(64, 48)
        self.query = nn.Linear(48, 48)
        self.location_conv = nn.Conv1d(1, 48, 5, padding=2, bias=False)
        self.score = nn.Linear(48, 1)
        self.decoder = nn.GRUCell(32 + 64, 48)
        self.out = nn.Linear(48 + 64, 257)

    def start(self, x):
        mask = x != PAD
        z, _ = self.encoder(self.embedding(x))
        h = torch.tanh(self.initial((z * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)))
        a = mask.float() / mask.sum(1, keepdim=True)
        return z, self.key(z), mask, h, a

    def step(self, z, k, mask, h, a, prev):
        position = self.location_conv(a[:, None]).transpose(1, 2)
        if not self.location:
            # Equal-size and equal learned parameter set; remove output-cycle
            # location memory but retain a position feature from the prompt.
            uniform = mask.float() / mask.sum(1, keepdim=True)
            position = self.location_conv(uniform[:, None]).transpose(1, 2)
        score = self.score(torch.tanh(k + self.query(h)[:, None] + position)).squeeze(-1)
        a = score.masked_fill(~mask, -torch.inf).softmax(-1)
        context = (a[..., None] * z).sum(1)
        h = self.decoder(torch.cat([self.embedding(prev), context], -1), h)
        return self.out(torch.cat([h, context], -1)), h, a

    def forward(self, x, y):
        z, k, m, h, a = self.start(x)
        prev = torch.full((len(x),), PAD, dtype=torch.long)
        outputs = []
        for target in y.unbind(1):
            logits, h, a = self.step(z, k, m, h, a, prev)
            outputs.append(logits)
            prev = target
        return torch.stack(outputs, 1)

    @torch.no_grad()
    def generate(self, x, limit=8):
        z, k, m, h, a = self.start(x)
        prev = torch.full((len(x),), PAD, dtype=torch.long)
        rows = [[] for _ in x]
        stopped = [False] * len(x)
        for _ in range(limit):
            logits, h, a = self.step(z, k, m, h, a, prev)
            prev = logits.argmax(-1)
            for i, v in enumerate(prev.tolist()):
                if not stopped[i]:
                    rows[i].append(v)
                    stopped[i] = v in (10, PAD)
        return [bytes(v for v in row if v < 256) for row in rows]


def sample(rng, digits, form):
    lo = 10 ** (digits - 1)
    hi = 10 ** digits
    a, b = rng.randrange(lo, hi), rng.randrange(lo, hi)
    # Swap two decimal positions in first operand, preserving complete
    # prompt byte multiset and changing true output.
    s = list(str(a))
    if s[0] == s[-1] or s[-1] == '0':
        return None
    s[0], s[-1] = s[-1], s[0]
    c = int(''.join(s))
    def case(v):
        if form == 'sum':
            p = f'sum(({v},{b}))='
        elif form == 'spaces':
            p = f'sum( ( {v} , {b} ) ) ='
        elif form == 'operator':
            p = f'{v}+{b}='
        else:
            raise ValueError(form)
        return p.encode(), (str(sum((v,b)))+'\n').encode()
    return [case(a),case(c)]


def make(rng, count, digits, form, forbidden, noncopy):
    pairs = []
    for _ in range(count * 500):
        pair = sample(rng, digits, form)
        if pair is None or any(p in forbidden for p,_ in pair):
            continue
        if noncopy and not all(set(y)-set(p)-{10} for p,y in pair):
            continue
        forbidden.update(p for p,_ in pair)
        pairs.extend(pair)
        if len(pairs)==count*2:
            return pairs
    raise RuntimeError('insufficient samples')


def encode(rows):
    x = torch.full((len(rows),max(len(p) for p,_ in rows)),PAD,dtype=torch.long)
    y = torch.full((len(rows),max(len(a) for _,a in rows)),PAD,dtype=torch.long)
    for i,(p,a) in enumerate(rows):
        x[i,:len(p)] = torch.tensor(list(p))
        y[i,:len(a)] = torch.tensor(list(a))
    return x,y


@torch.no_grad()
def eval_panel(model, rows):
    x,y = encode(rows)
    logits = model(x,y)
    pred = model.generate(x)
    flags = [a==b for a,(_,b) in zip(pred,rows,strict=True)]
    return {'exact':sum(flags),'pair_exact':sum(a and b for a,b in zip(flags[::2],flags[1::2],strict=True)),
            'n':len(rows), 'bpb':float(F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=PAD)/np.log(2)),
            'prediction_hex':[p.hex() for p in pred]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    forbidden=set()
    held={n: make(random.Random(909+i),48,d,f,forbidden,True) for i,(n,d,f) in enumerate(
        [('same',2,'sum'),('long',3,'sum'),('format',2,'spaces'),('new_expression',2,'operator')])}
    results={'held':{n:[[p.hex(),y.hex()] for p,y in pairs] for n,pairs in held.items()},'rows':[]}
    for seed in (1423,1427):
        rng=random.Random(seed)
        train=[]
        seen=set(forbidden)
        for _ in range(a.steps):
            rows=make(rng,8,2,'sum',seen,False)
            train.append(rows)
        for loc in (False,True):
            torch.manual_seed(seed)
            model=ByteExecutor(loc)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            for rows in train:
                x,y=encode(rows)
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(x,y).flatten(0,1),y.flatten(),ignore_index=PAD)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            model.eval()
            result={'seed':seed,'location':loc,'steps':a.steps,'examples':16*a.steps,'parameters':sum(p.numel() for p in model.parameters()),
            'train_sha256':hashlib.sha256(b''.join(p for b in train for p,_ in b)).hexdigest(),
            'panels':{k:eval_panel(model,rows) for k,rows in held.items()}}
            flat=[row for batch in train for row in batch]
            baseline={}
            for k,rows in held.items():
                # Majority answer under training distribution; explicit CPython oracle.
                from collections import Counter
                most=Counter(y for _,y in flat).most_common(1)[0][0]
                flags=[y==most for _,y in rows]
                baseline[k]={'majority':sum(flags),'interpreter':len(rows)}
            result['baseline']=baseline
            results['rows'].append(result)
            np.savez_compressed(a.out/f'{seed}_{int(loc)}.npz',**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            (a.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
            print(seed,loc,{k:(v['exact'],v['pair_exact']) for k,v in result['panels'].items()},flush=True)


if __name__=='__main__':
    main()
