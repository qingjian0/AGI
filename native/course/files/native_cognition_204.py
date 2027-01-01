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
# 9 basis observations uniquely determine an affine map for each assumed offset.
anchors=np.array([0,1,2,4,8,16,32,64,128])
free=np.setdiff1d(BYTE,anchors)
def recover(x,obs):
    a=(obs[:9].astype(int)[None,:]-BYTE.astype(int)[:,None]).astype('B')
    m=np.repeat(a[:,:1],256,axis=1)
    for j in range(8):
        m[:,(BYTE&(1<<j))!=0]^=a[:,[j+1]]^a[:,[0]]
    y=m+BYTE[:,None]
    keep=(y[:,x]==obs).all(1)
    return m[keep],y[keep],BYTE[keep]
def data(ids,r,n):
    rows=[]
    for i in ids:
        k=int(r.integers(256))
        y=(Y[i].astype(int)+k).astype('B')
        x=np.r_[anchors,r.choice(free,n-9,replace=False)]
        m,p,c=recover(x,y[x])
        assert k in c
        count=len(c)
        _,freq=np.unique(p,axis=0,return_counts=True)
        assert (freq%4==0).all()
        # Eight sampled positions record only whether any candidate disagrees.
        u=np.setdiff1d(BYTE,x)
        disagree=(p[:,u]!=p[:1,u]).any(0)
        f=disagree[r.choice(len(u),8,replace=False)].astype(float)
        match=p[:,u]==y[u]
        best=min(np.bincount(col).max() for col in p[:,u].T) if len(freq)>1 else count
        t=next((j for j,col in enumerate(p[:,u].T) if np.bincount(col).max()==best),0)
        surviving=(p==y).all(1)
        internal=m[:,0]
        truth=Y[i,0]
        # Reading high bits of the latent byte, not the final output.
        exact1=((internal>>7)==(truth>>7))
        exact2=((internal>>6)==(truth>>6))
        assert surviving.sum()==4 and (surviving&exact1).sum()==2 and (surviving&exact2).sum()==1
        rows.append([*f,len(freq)>1,count,len(freq),match[:,t].sum()==4,(match.sum(0)==4).mean(),exact2.sum()==1,(internal==truth).sum()==1,freq.max()>4,freq.max()])
    return np.array(rows)
def run(seed):
    r=np.random.default_rng(20400+seed)
    trn=data(r.choice(tr,768,False),r,16)
    X=trn[:,:8];Y0=trn[:,8:9]
    w=r.normal(0,.2,(8,12));v=r.normal(0,.2,(12,1));a=np.zeros(12);b=np.zeros(1)
    for t in range(800):
        j=r.integers(len(X),size=64);h=np.tanh(X[j]@w+a)
        d=(1/(1+np.exp(-(h@v+b)))-Y0[j])/64
        g=d@v.T*(1-h*h)
        w-=.2*X[j].T@g;a-=.2*g.sum(0);v-=.2*h.T@d;b-=.2*d.sum(0)
    if seed==0:np.savez('native_cognition_204_seed0.npz',w=w,a=a,v=v,b=b)
    out={}
    for n in (12,16,24):
        z=data(te[seed*256:seed*256+256],r,n)
        y=z[:,8]>0
        pred=(np.tanh(z[:,:8]@w+a)@v+b).ravel()>0
        rule=z[:,:8].any(1)
        out[n]=[int(y.sum()),int((pred==y).sum()),int((rule==y).sum()),int((~pred&y).sum()),int((pred&~y).sum()),*z[:,9:15].sum(0).tolist(),float(z[y,11].sum()),float(z[y,12].sum()),int(z[:,15].sum()),int(z[:,16].max())]
    return out
raw=[run(i) for i in SEEDS]
total={k:np.sum([a[k] for a in raw],0).tolist() for k in raw[0]}
print(total)
with open('native_cognition_204_results.json','w') as f:json.dump(dict(n_per_setting=1280,columns='ambiguous net_correct rule_correct false_stop unnecessary_query candidate_sum class_sum active_unique_sum random_unique_expected_sum two_bits_unique_sum full_byte_unique_sum active_on_ambiguous random_on_ambiguous larger_groups max_group_per_seed_sum'.split(),total=total,raw=raw),f,indent=2)
