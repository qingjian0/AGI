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
def maps(a):
    return [a,a^(((a&1)*((a>>1)&1))<<2),np.where(a&1,a^((a>>1)&2),a),(a.astype(int)+37).astype('B'),(a.astype(int)+19).astype('B')]
forward=np.array(maps(BYTE)[:4])
inverse=forward.argsort(1)
def features(x,y):
    a=inverse[:,y]
    votes=BIT[a].transpose(0,1,3,2)@ALL[x]
    mask=abs(votes).argmax(-1)
    val=np.take_along_axis(votes,mask[...,None],-1)[...,0]
    err=(16-abs(val))/2
    return np.vstack([err.sum(-1),err.max(-1),(err>0).sum(-1)]).T/8,mask,np.sign(val)
def run(seed):
    r=np.random.default_rng(20100+seed)
    order=r.random((256,256)).argsort(1)
    x,q=order[:,:16],order[:,16:]
    rng=np.random.default_rng(20200+seed)
    ids=rng.choice(tr,1024,replace=False)
    train=np.concatenate(maps(Y[ids])[:4])
    test=maps(Y[te[seed*256:seed*256+256]])
    assert set(map(bytes,train)).isdisjoint(map(bytes,np.concatenate(test)))
    tx=rng.random(train.shape).argsort(1)[:,:16]
    X=features(tx,np.take_along_axis(train,tx,1))[0]
    labels=np.repeat(np.arange(4),1024)
    W=rng.normal(0,.2,(12,24));v=rng.normal(0,.2,(24,4))
    for _ in range(1200):
        j=rng.integers(len(X),size=128)
        h=np.tanh(X[j]@W);p=np.exp(h@v);p/=p.sum(1,keepdims=True)
        p[np.arange(128),labels[j]]-=1
        W-=.1*X[j].T@((p@v.T)*(1-h*h))/128
        v-=.1*h.T@p/128
    if seed==0:np.savez('native_cognition_202_seed0.npz',W=W,v=v,forward=forward)
    out={}
    for name,y in zip(['same','and','branch','carry','new19'],test):
        f,m,s=features(x,np.take_along_axis(y,x,1))
        err=f[:,:4]
        best=err.argmin(1)
        gate=np.where(err[:,0]>0,1,0)
        residual=np.where(err[:,0]-err[np.arange(256),best]>=.25,best,0)
        net=(np.tanh(f@W)@v).argmax(1)
        truth=np.take_along_axis(y,q,1)
        for method,choice in [('fixed',best*0),('expand',gate),('competition',best),('residual',residual),('network',net)]:
            j=np.arange(256)
            z=ALL[q[:,:,None],m[choice,j][:,None,:]]*s[choice,j][:,None,:]
            pred=forward[choice[:,None],np.packbits(z>0,axis=2)[:,:,0]]
            ok=pred==truth
            out[name+'_'+method]=[ok.mean(),ok.all(1).mean(),(choice!=0).mean()]
    return out
raw=[run(i) for i in SEEDS]
mean={k:np.mean([d[k] for d in raw],0).tolist() for k in raw[0]}
for k,v in mean.items():print(k,np.round(v,4))
with open('native_cognition_202_results.json','w') as f:json.dump(dict(columns=['byte','whole','switch'],mean=mean,raw=raw),f,indent=2)
