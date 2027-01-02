"""New-file transfer and old spatial retention; frozen seed 8411, no selection."""
import hashlib
import io
import json
import keyword
import random
import sysconfig
import tokenize
from collections import defaultdict
from pathlib import Path

import numpy as np

from .graph_transfer import (
    FUNCS,
    LINE,
    ROOT,
    START,
    batch,
    compile_graph,
    compile_scores,
    measure,
    rr,
)
from .local_state import NEAR, P, draw, fit, mask


def fresh():
    root=Path(sysconfig.get_path('stdlib'))
    names=['configparser','csv','doctest','gettext','optparse','pickle','shlex','shutil','tempfile','unittest/case']
    prior=json.loads((ROOT/'neural_state.json').read_text())['runs'][0]['hashes']
    assert not set(names).intersection(prior)
    hashes={}
    data=[]
    groups=[]
    for name in names:
        raw=(root/(name+'.py')).read_bytes()
        hashes[name]=hashlib.sha256(raw).hexdigest()
        blocks=len(raw.splitlines())//441
        hits=defaultdict(set)
        for t in tokenize.tokenize(io.BytesIO(raw).readline):
            if t.type==tokenize.NAME and len(t.string)>=3 and not keyword.iskeyword(t.string):
                block,index=divmod(t.start[0]-1,441)
                if block<blocks: hits[block,t.string].add(index)
        for key,lines in sorted(hits.items()):
            if 3<=len(lines)<=30:
                bits=np.zeros(441,bool)
                bits[list(lines)]=True
                data.append(bits)
                groups.append(name)
    return np.array(data),np.array(groups),hashes


def audit():
    data,groups,hashes=fresh()
    order=np.linspace(0,440,72,dtype=int)
    grid_order,_=fit(33201)
    rng=np.random.default_rng(60391)
    tasks={}
    for kind in ('rect','tiny','ring','dual'):
        targets=[]
        for _ in range(384):
            y=mask(draw(rng,'rect' if kind=='rect' else 'tiny'),P)
            if kind=='ring': y=np.abs(P-rng.integers(-6,7,2)).max(1)==3
            if kind=='dual': y|=mask(draw(rng,'tiny'),P)
            targets.append(y)
        tasks[kind]=np.array(targets)
    weights=json.loads((ROOT/'graph_weights.json').read_text())
    report={}
    for name,params in dict(base=START,**weights).items():
        p=list(map(np.asarray,params))
        old=[*p[:2],*rr.BASE[2:]]
        use=batch(data,order,compile_scores(old,1),LINE,'long')
        by_file={k:measure(data[groups==k],use[groups==k]) for k in sorted(set(groups))}
        grid={k:measure(y,batch(y,grid_order,compile_scores(old,0),NEAR,'long')) for k,y in tasks.items()}
        r=random.Random(49275)
        results=[]
        for f in FUNCS:
            for _ in range(12):
                x,ends,gold,run=compile_graph(f,128,r)
                logits=rr.forward(x,p)[1]
                edges=[int(np.argmax(logits[a:b])) for a,b in zip([0,*ends[:-1]],ends)]
                results.append(int(np.array_equal(gold,edges) and run(edges)[0]))
        report[name]={'total': measure(data,use),'by_file': by_file,'grid': grid,'extra_graphs': sum(results)}
        print(name,report[name]['total'],{k:v[1] for k,v in grid.items()},sum(results))
    return {'seed': 8411,'hashes': hashes,'results': report}


if __name__=='__main__':
    (ROOT/'test_graph_transfer.json').write_text(json.dumps(audit()))
