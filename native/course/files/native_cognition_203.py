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
# Compare inverse-shift fitting and restricted catalog search on synthetic maps.
K=np.arange(64)
def features(x,y):
    return (np.einsum('bki,bkj->bij',np.concatenate([BIT[x],np.ones((*x.shape,1))],2),BIT[y])/4).reshape(len(y),72)
def fit(r):
    w=r.normal(0,.12,(72,96));v=r.normal(0,.1,(96,64))
    for _ in range(1200):
        i=r.choice(tr,128)
        x=r.integers(256,size=(128,16));k=r.integers(256,size=128)
        f=features(x,(Y[i[:,None],x]+k[:,None])%256)
        h=np.tanh(f@w);z=h@v
        p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        p[np.arange(128),k%64]-=1
        w-=.001*f.T@((p@v.T)*(1-h*h));v-=.001*h.T@p
    return w,v
def run(seed):
    r=np.random.default_rng(seed+203)
    w,v=fit(r)
    if seed==0:np.savez('native_cognition_203_seed0.npz',w=w,v=v)
    rows=[]
    for j in te[seed*128:seed*128+128]:
        k=int(r.integers(256));truth=(Y[j].astype(int)+k)%256
        order=r.permutation(256);x=order[:16];y=truth[x];q=order[16:]
        def recover(c):
            votes=BIT[(y[None,:]-c[:,None])%256].transpose(0,2,1)@ALL[x]
            m=abs(votes).argmax(2)
            sign=np.sign(np.take_along_axis(votes,m[:,:,None],2)[:,:,0])
            pred=np.packbits(ALL[q[:,None],m[:,None,:]]*sign[:,None,:]>0,axis=2)[:,:,0]
            return (pred+c[:,None])%256,(abs(votes).max(2)==16).all(1)
        pred,good=recover(K)
        assert good[k%64]
        choices=K[good]
        net=(np.tanh(features(x[None],y[None])@w)@v).argmax()
        pool=pred[good]
        # Restricted prior: catalog contains all 11965 original base programs.
        def matches(xx):
            ids=np.arange(len(Y));offset=(y[0]-Y[:,xx[0]].astype(int))%256
            for ii,t in enumerate(xx[1:],1):
                ids=ids[(Y[ids,t]+offset[ids])%256==y[ii]]
            return ids,offset[ids]
        ids,offset=matches(x)
        assert j in ids
        variants=(Y[ids][:,q]+offset[:,None])%256
        full=(variants==truth[q]).all(1)
        def score(p):return [(p==truth[q]).mean(),(p==truth[q]).all()]
        majority=np.array([np.bincount(col).argmax() for col in pool.T])
        def ask(t):
            a=np.r_[x,q[t]];b=np.r_[y,truth[q[t]]];votes=BIT[(b[None,:]-K[:,None])%256].transpose(0,2,1)@ALL[a];m=abs(votes).argmax(2);i=np.flatnonzero((abs(votes).max(2)==17).all(1))[0];sign=np.sign(votes[i,np.arange(8),m[i]]);z=np.packbits(ALL[q[:,None],m[i]]*sign>0,axis=1)[:,0];return ((z.astype(int)+i)%256==truth[q]).all()
        active=np.argmin([np.bincount(c).max() for c in pool.T])
        rows.append([*score(pred[37]),*score(pred[net]),*score(pool[0]),*score(majority),*score(variants[0]),net==k%64,choices[0]==k%64,len(choices),len(choices)==1,len(ids),len(np.unique(offset[full]))==1,offset[0]==k,ask(active),ask(0)])
    return np.mean(rows,0).tolist()
raw=[run(i) for i in range(5)]
report=dict(columns='fixed37_byte fixed37_all net_byte net_all search_byte search_all vote_byte vote_all catalog_byte catalog_all net_class search_class classes unique_class catalog_count catalog_unique_k_full catalog_k active_all random_all'.split(),mean=np.mean(raw,0).tolist(),raw=raw)
print(dict(zip(report['columns'],report['mean'])))
with open('native_cognition_203_results.json','w') as f:json.dump(report,f,indent=2)
