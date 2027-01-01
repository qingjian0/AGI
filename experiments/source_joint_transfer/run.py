"""Train shared delta decoder on new source/call outcomes plus old text."""
import fnmatch
import hashlib
import inspect
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter
from urllib.parse import _splitparams

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.independent_semantics import evaluate_binary, evaluate_semantics
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import evaluate

FAMILIES = (fnmatch.fnmatchcase, statistics.multimode, _splitparams)
ROOT = Path(__file__).parent


def digest(x):
    return hashlib.sha256(x).hexdigest()


def pair(rng, function):
    a,b = ("".join(rng.choices("abcdefghijklm",k=3)) for _ in range(2))
    while b==a:
        b="".join(rng.choices("abcdefghijklm",k=3))
    if function is fnmatch.fnmatchcase:
        args=((a+b,a+"*"),(b+a,a+"*"))
    elif function is statistics.multimode:
        args=((a+b,), (b+a,))
        # Distinct identifier tokens, rather than characters with unequal counts.
        args=(([a,b,a,b],),([b,a,b,a],))
    else:
        args=((a+";"+b,), (b+";"+a,))
    name=function.__name__
    calls=[f"{name}({', '.join(repr(x) for x in arg)})".encode() for arg in args]
    returns=[repr(function(*arg)).encode() for arg in args]
    assert Counter(calls[0])==Counter(calls[1]) and returns[0]!=returns[1]
    return calls,returns


def examples(rng, function, include_source):
    calls, returns = pair(rng,function)
    raw=inspect.getsource(function).encode()
    source=raw+b"\n" if include_source else b""
    expected=rng.choice(returns)
    rows=[]
    for call, answer in zip(calls,returns,strict=True):
        # Source-conditioned full-return supervision and separately formatted binary test.
        rows.append((source+b">>> "+call+b"\n",answer+b"\n"))
        rows.append((source+function.__module__.encode()+b"."+call+b" == "+expected+b" -> ",
                     b"1" if answer==expected else b"0"))
    return rows


def batch(rows):
    n=max(len(x)+len(y)-1 for x,y in rows)
    a,b,m,v=[],[],[],[]
    for x,y in rows:
        seq=x+y
        pad=n-len(seq)+1
        a.append(list(seq[:-1]+bytes(pad)))
        b.append(list(seq[1:]+bytes(pad)))
        m.append([False]*(len(x)-1)+[True]*len(y)+[False]*pad)
        v.append([True]*(len(seq)-1)+[False]*pad)
    return torch.tensor(a),torch.tensor(b),torch.tensor(m),torch.tensor(v)


def loss(model, data):
    x,y,m,*valid=data
    logits=model(x,mask=valid[0] if valid else None)
    return F.cross_entropy(logits[m],y[m])


def eval_all(model,old):
    direct=evaluate_semantics(model,seed=20270103,pairs=8,batch=16)
    binary=evaluate_binary(model,seed=20270103,pairs=8,batch=16)
    return {"direct":{k:{x:y for x,y in v.items() if x!="cases"} for k,v in direct.items()},
            "binary":binary,"old_tasks":evaluate(model,old)}


def main():
    torch.set_num_threads(1)
    path=Path("experiments/unified_sequence/delta_joint.npz")
    with np.load(path) as data:
        weights={k:torch.tensor(data[k]) for k in data.files}
    seed=911
    d=SequenceData(seed=seed,context=128)
    held={t:d.batch(t,"held",32,rng=random.Random(seed+i+200))
          for i,t in enumerate(("language","memory","correction","semantic"))}
    rk=random.Random(seed+99)
    train=[]
    for i in range(60):
        f=FAMILIES[i%len(FAMILIES)]
        state=rk.getstate()
        with_source=examples(rk,f,True)
        rk.setstate(state)
        no_source=examples(rk,f,False)
        assert [y for _,y in with_source]==[y for _,y in no_source]
        old=d.batch("language","train",4,rng=random.Random(seed+i+300))
        train.append((batch(with_source),batch(no_source),old))
    rows={}
    for mode in ("initial","no_source","source"):
        torch.manual_seed(seed)
        model=UnifiedSequence(width=32,memory=True)
        model.load_state_dict(weights)
        curve=[]
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        start=perf_counter()
        for i,(with_src,no_src,old) in enumerate(train if mode!="initial" else []):
            opt.zero_grad(set_to_none=True)
            new=loss(model,with_src if mode=="source" else no_src)
            lang=loss(model,old)
            total=(new+lang)*.5
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if (i+1)%15==0:
                curve.append({"step":i+1,"new_bpb":float(new.detach())/math.log(2),
                              "old_bpb":float(lang.detach())/math.log(2)})
        elapsed=perf_counter()-start
        rows[mode]={"steps":len(train) if mode!="initial" else 0,
                    "train_seconds":elapsed,"curve":curve,"held":eval_all(model,held)}
        if mode!="initial":
            np.savez_compressed(ROOT/f"{mode}.npz",**{k:v.detach().numpy()
                              for k,v in model.state_dict().items()})
            rows[mode]["sha256"]=digest((ROOT/f"{mode}.npz").read_bytes())
        (ROOT/"results.json").write_text(json.dumps({"base_sha256":digest(path.read_bytes()),
            "seed":seed,"families":{f.__module__+"."+f.__name__:digest(inspect.getsource(f).encode())
            for f in FAMILIES},"old_data":d.manifest(),"rows":rows},indent=2)+"\n")
        print(mode,json.dumps(rows[mode]),flush=True)


if __name__=="__main__":
    main()
