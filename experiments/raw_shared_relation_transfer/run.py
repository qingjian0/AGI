"""Raw-byte relation transfer from NAME occurrences to actual CPython stores/loads.

Token boundaries and local trace histories are supplied. No precomputed name
equality features at inference; learned byte embeddings and shared distances.
The exact-name rule is a deliberately strong external upper bound.
"""
import hashlib
import io
import json
import keyword
import random
import sysconfig
import tokenize
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.raw_name_relation import RawNameRelation as RawRelation
from experiments.binding_execution.runtime_data import collect

OUT = Path(__file__).parent
SEEDS = (17491, 17497, 17509)
WIDTH = 48
SOURCE_TRAIN = ('argparse', 'dataclasses', 'pathlib', 'tarfile', 'statistics', 'textwrap')
SOURCE_HELD = ('ast', 'decimal', 'enum', 'functools', 'logging/__init__', 'pprint')
ARMS = ('fresh60', 'related', 'shuffled', 'target240')
BATCH = 32


def source_cases(files, size=16):
    root = Path(sysconfig.get_path('stdlib'))
    result = {}
    hashes = {}
    for name in files:
        path = root / (name+'.py')
        if not path.exists():
            continue
        data = path.read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        history = []
        rows = []
        for tok in tokenize.tokenize(io.BytesIO(data).readline):
            if tok.type != tokenize.NAME or keyword.iskeyword(tok.string):
                continue
            key = tok.string
            if len(history) >= size and key in history[-size:]:
                window = tuple(history[-size:][::-1])
                if max(len(x.encode()) for x in (key,*window)) <= WIDTH:
                    rows.append((key,window,window.index(key)))
            history.append(key)
        result[name] = rows
    return result,hashes


def runtime_cases(size):
    rows,hashes = collect(size)
    result = {}
    for (split,name), values in rows.items():
        result[(split,name)] = [(q,tuple(k for k,_ in history),target)
                               for q,history,_,target in values
                               if max(len(x.encode()) for x in (q,*(k for k,_ in history)))<=WIDTH]
    return result,hashes


def sample_rows(rows, count, seed):
    if len(rows)<=count:
        return rows
    rng=random.Random(seed)
    return [rows[i] for i in sorted(rng.sample(range(len(rows)),count))]


def encode(rows):
    maxw=max(len(s.encode()) for q,win,_ in rows for s in (q,*win))
    x=np.full((len(rows),len(rows[0][1])+1,maxw),256,np.int64)
    for i,(query,win,_) in enumerate(rows):
        for j,key in enumerate((query,*win)):
            z=list(key.encode())
            x[i,j,:len(z)]=z
    y=np.asarray([i for _,_,i in rows],np.int64)
    return torch.from_numpy(x),torch.from_numpy(y)


def renamed(rows,seed):
    """Independent within-episode bijective names, preserving true relation."""
    rng=random.Random(seed)
    result=[]
    for q,win,y in rows:
        mapping={}
        for name in (q,*win):
            if name not in mapping:
                while True:
                    s='z'+''.join(rng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_',k=rng.randint(3,12)))
                    if s not in mapping.values():
                        break
                mapping[name]=s
        result.append((mapping[q],tuple(mapping[k] for k in win),y))
    return result


def exact(rows):
    return sum(win.index(q)==y for q,win,y in rows)


@torch.no_grad()
def evaluate(model,data):
    x,y=data
    pred=[]
    for i in range(0,len(x),128):
        pred.extend(model(x[i:i+128]).argmax(-1).tolist())
    correct=np.asarray(pred)==y.numpy()
    return [int(correct.sum()),len(correct)]


def digest(rows):
    return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()


def main():
    torch.set_num_threads(1)
    st,sh=source_cases(SOURCE_TRAIN)
    sv,svh=source_cases(SOURCE_HELD)
    rt,rh=runtime_cases(16)
    r64,rh64=runtime_cases(64)
    assert rh==rh64
    source=[r for name,v in st.items() for r in sample_rows(v,2500,109)]
    target=[r for (s,name),v in rt.items() if not s for r in v]
    # Real code holdout by module, independent of source training files.
    panels={f'source/{k}':sample_rows(v,500,111) for k,v in sv.items() if v}
    for size,data in [(16,rt),(64,r64)]:
        panels.update({f'runtime{size}/{k}':sample_rows(v,800,113)
                       for (s,k),v in data.items() if s and v})
    panels['runtime16/renamed']=renamed([r for k,v in panels.items()
                                        if k.startswith('runtime16/') for r in v],17777)
    for p,v in panels.items():
        assert exact(v)==len(v),(p,exact(v),len(v))
    sx,sy=encode(source)
    tx,ty=encode(target)
    held={k:encode(v) for k,v in panels.items()}
    result={"seeds":SEEDS,"arms":ARMS,"source_hashes":sh,"held_source_hashes":svh,
            "runtime_hashes":rh,"source_train":len(source),"target_train":len(target),
            "source_train_sha256":digest(source),"target_train_sha256":digest(target),
            "panels":{k:{"count":len(v),"sha256":digest(v),"exact_symbolic":exact(v),
                         "recent":sum(y==0 for _,_,y in v)} for k,v in panels.items()},
            "rows":[]}
    for seed in SEEDS:
        rg=np.random.default_rng(seed)
        srcidx=rg.integers(len(sx),size=(180,BATCH))
        tgtidx=rg.integers(len(tx),size=(240,BATCH))
        wrong=rg.integers(1,sx.shape[1]-1,size=(180,BATCH))
        for arm in ARMS:
            torch.manual_seed(seed)
            m=RawRelation()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            if arm in ('related','shuffled'):
                schedule=[(sx,sy,idx,wrong[j] if arm=='shuffled' else None)
                          for j,idx in enumerate(srcidx)]
                schedule += [(tx,ty,idx,None) for idx in tgtidx[-60:]]
            elif arm=='target240':
                schedule=[(tx,ty,idx,None) for idx in tgtidx]
            else:
                schedule=[(tx,ty,idx,None) for idx in tgtidx[-60:]]
            before={k:evaluate(m,v) for k,v in held.items()} if arm=='fresh60' else None
            mid=None
            for step,(x,y,idx,bad) in enumerate(schedule):
                labels=y[idx]
                if bad is not None:
                    labels=(labels+torch.from_numpy(bad))%(x.shape[1]-1)
                loss=F.cross_entropy(m(x[idx]),labels)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step==179:
                    mid={k:evaluate(m,v) for k,v in held.items()}
            m.eval()
            path=OUT/f'{seed}_{arm}.npz'
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
            scores={k:evaluate(m,v) for k,v in held.items()}
            row={"seed":seed,"arm":arm,"updates":len(schedule),
                 "exposures":len(schedule)*BATCH,"parameters":sum(v.numel() for v in m.parameters()),
                 "pretraining":mid,"initial":before,"scores":scores,
                 "weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                 "loss":float(loss.detach())}
            result["rows"].append(row)
            print(seed,arm,{k:v for k,v in scores.items() if '/difflib' in k or 'renamed' in k},flush=True)
            (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
