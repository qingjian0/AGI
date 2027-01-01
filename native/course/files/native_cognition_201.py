import os
for name in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ[name] = '1'
import argparse
from pathlib import Path
import json
import sys
import numpy as np

STEM = 'native_cognition_200_v2'
SEEDS = range(5)
GROUP = 32
N_NEW = 512
MODES = ('random', 'designed', 'disjoint', 'disjoint_design')
BYTE = np.arange(256, dtype=np.uint8)
BIT = np.unpackbits(BYTE[:, None], axis=1).astype('f') * 2 - 1
SIGN = np.array([(-1)**k.bit_count() for k in range(256)], dtype='f')
MASKS = np.array([k for k in range(256) if k.bit_count() <= 2])
LOW = SIGN[BYTE[:, None] & MASKS]
ALL = SIGN[BYTE[:, None] & BYTE]


def build():
    ops = [lambda x: ((x * 2) % 256) + (x >> 7), lambda x: x ^ 1,
           lambda x: x ^ (x >> 1), lambda x: ((x & 85) << 1) | ((x & 170) >> 1)]
    tables = [bytes(map(f, range(256))) for f in ops]
    pool = {bytes(range(256)): 0}
    for depth in range(8):
        for table, length in list(pool.items()):
            if length == depth:
                for transform in tables:
                    pool.setdefault(table.translate(transform), depth + 1)
    Y = np.frombuffer(b''.join(pool), dtype=np.uint8).reshape(-1, 256)
    depths = np.array(list(pool.values()))
    assert len(Y) == 11965 and (depths == 8).sum() == 7763
    # Check every row of every map via its values on zero and the eight unit inputs.
    check = np.repeat(Y[:, :1], 256, axis=1)
    for j in range(8):
        bit = 1 << j
        check[:, (BYTE & bit) != 0] ^= (Y[:, [bit]] ^ Y[:, :1])
    assert np.array_equal(check, Y)
    return Y, np.flatnonzero(depths < 8), np.flatnonzero(depths == 8)


Y,tr,te=build()
seen=set(map(bytes,Y))
def nonlinear(t):
    rec=np.full(256,t[0],np.uint8)
    for j in range(8):
        i=1<<j
        rec[(BYTE&i)>0]^=t[i]^t[0]
    return not np.array_equal(t,rec)
def run(seed):
    r=np.random.default_rng(20100+seed)
    n=256
    a=Y[te[seed*n:seed*n+n]]
    # Target identities disjoint across all groups; same latent map paired.
    cases={'same':a}
    for name,f in [('and',lambda z:z^(((z&1)*((z>>1)&1))<<2)),
                   ('branch',lambda z:np.where(z&1,z^((z>>1)&2),z)),
                   ('carry',lambda z:(z.astype(int)+37).astype(np.uint8))]:
        y=f(a).astype(np.uint8)
        for t in y:
            assert nonlinear(t) and bytes(t) not in seen
            seen.add(bytes(t))
        cases[name]=y
    out={}
    order=r.random((n,256)).argsort(1)
    for k in [16,32,64]:
        x,q=order[:,:k],order[:,k:]
        for name,y in cases.items():
            obs=np.take_along_axis(y,x,1)
            truth=np.take_along_axis(y,q,1)
            # Fit each output bit on the support only, with two inductive biases.
            X=np.concatenate([BIT[x],np.ones((n,k,1))],2)
            W=np.linalg.solve(X.transpose(0,2,1)@X+.01*np.eye(9),X.transpose(0,2,1)@BIT[obs])
            pred=np.packbits((BIT[q]@W[:,:8]+W[:,8:])>0,axis=2)[:,:,0]
            votes=BIT[obs].transpose(0,2,1)@ALL[x]
            m=abs(votes).argmax(2)
            sign=np.sign(np.take_along_axis(votes,m[:,:,None],2)[:,:,0])
            aff=np.packbits(ALL[q[:,:,None],m[:,None,:]]*sign[:,None,:]>0,axis=2)[:,:,0]
            near=np.bitwise_xor(q[:,:,None],x[:,None,:])
            dist=np.array([i.bit_count() for i in range(256)],np.uint8)[near]
            nn=np.take_along_axis(obs,dist.argmin(2),1)
            for model,p in [('ridge',pred),('affine',aff),('nearest',nn)]:
                out[f'common_{k}_{name}_{model}']=float((p[:,-192:]==truth[:,-192:]).mean())
                out[f'{k}_{name}_{model}']=[float((p==truth).mean()),float((p==truth).all(1).mean()),float((BIT[p]==BIT[truth]).mean())]
    return out
raw=[run(i) for i in range(5)]
mean={k:np.mean([v[k] for v in raw],0).tolist() for k in raw[0]}
for k,v in mean.items():
 if k.startswith('common') and k.endswith('affine'):print(k,np.round(v,5))
with open('native_cognition_201_results.json','w') as f:json.dump(dict(columns=['byte','all_unseen','bit'],mean=mean,raw=raw),f,indent=2)
