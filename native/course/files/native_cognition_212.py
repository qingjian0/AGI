"""Python 3 + numpy. Only final values supervise anonymous action IDs."""
import numpy as np,json,itertools
def world(x,s):
    for i in s:
        x=(x+5,x*2,x-3)[i]
    return x
def novel(s):return any({i,j}=={0,1} for i,j in zip(s,s[1:]))
def run(seed):
    r=np.random.default_rng(seed)
    ids=r.permutation(3)
    def data(rows):
        x,s=zip(*rows)
        return np.array(x,float),ids[np.array(s)],np.array([world(a,b) for a,b in rows],float)
    def forward(p,x,s):
        h=x.copy();J=np.zeros((len(x),6));idx=np.arange(len(x))
        for i in s.T:
            J*=p[i,None]
            J[idx,i]+=h;J[idx,i+3]+=1
            h=h*p[i]+p[i+3]
        return h,J
    train=[(a,s) for s in itertools.product(range(3),repeat=3) if not novel(s) for a in range(1,11)]
    x,s,y=data(train)
    p=r.normal([1,1,1,0,0,0],.2)
    for t in range(80):
        h,J=forward(p,x,s);e=h-y
        if np.max(abs(e))<1e-11:break
        step=np.linalg.lstsq(J,e,rcond=None)[0]
        for k in range(30):
            z=p-step*2.**-k
            if np.linalg.norm(forward(z,x,s)[0]-y)<np.linalg.norm(e):break
        else:break
        p=z
    def bag(x,s):
        counts=np.column_stack([(s==i).sum(1) for i in range(3)])
        return np.c_[x,counts,x[:,None]*counts]
    w=np.linalg.lstsq(bag(x,s),y,rcond=None)[0]
    out=dict(ids=ids.tolist(),parameters=p.tolist(),bag=w.tolist(),ntrain=len(x),steps=t)
    def test(name,rows):
        a,b,c=data(rows)
        preds=[bag(a,b)@w,forward(p,a,b)[0]]
        h=a.copy()
        for i in b.T:h=np.rint(p[i]*h+p[i+3])
        preds.append(h)
        out[name]=[[float(np.mean(np.rint(v)==c)),float(np.max(abs(v-c)))] for v in preds]
        return preds,c
    test('train',train)
    test('held3',[(a,s) for s in itertools.product(range(3),repeat=3) if novel(s) for a in range(1,11)])
    preds,c=test('pair',[(a,s) for a in range(1,101) for s in [(0,1),(1,0)]])
    out['pair_both']=[float((np.rint(v)==c).reshape(-1,2).all(1).mean()) for v in preds]
    out['example']=[v[18:20].tolist() for v in preds]
    for n in (6,12,30,60):
        test(str(n),[(int(r.integers(11,101)),tuple(r.integers(3,size=n))) for _ in range(512)])
    return out
raw=[run(i) for i in range(10)]
mean={k:np.mean([o[k] for o in raw],axis=0).tolist() for k in ['train','held3','pair','pair_both','6','12','30','60']}
print(mean)
json.dump(dict(operations=['+5','*2','-3'],models=['bag','affine','round_each_step'],metrics=['rounded_accuracy','max_abs_error'],mean=mean,raw=raw),open('native_cognition_212_results.json','w'),indent=2)
