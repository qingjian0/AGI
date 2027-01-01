"""NumPy. Learn from 12/16 rows. Search stops at shortest consistent cost."""
import numpy as np,json
X=((np.arange(16)[:,None]>>np.arange(4))&1)
def pack(y):return int(y@(1<<np.arange(16)))
def search(mask,label,xor):
    levels=[{pack(x):name for x,name in zip(X.T,'ABCD')}]
    seen=set(levels[0])
    for n in range(6):
        if n:
            d={}
            def add(z,s):
                if z not in seen: d.setdefault(z,s)
            for z,s in levels[-1].items():add(z^65535,'~'+s)
            for j in range((n-1)//2+1):
                for a,s in levels[j].items():
                    for b,t in levels[n-1-j].items():
                        add(a&b,f'({s}&{t})');add(a|b,f'({s}|{t})')
                        if xor:add(a^b,f'({s}^{t})')
            levels.append(d);seen.update(d)
        choices=[z for z in levels[n] if (z&mask)==label]
        if choices:return choices,levels[n][choices[0]],n,len(seen)
    return [],None,None,len(seen)
def neural(r,y,mask):
    n=len(y);x=X*2.-1
    params=[r.normal(0,.5,(n,4,32)),np.zeros((n,1,32)),r.normal(0,.2,(n,32,1)),np.zeros((n,1,1))]
    m=[0]*4;v=[0]*4
    for step in range(1,302):
        w,b,u,c=params
        h=np.tanh(x@w+b);logits=h@u+c
        if step==301:return logits[:,:,0]>=0
        e=((1/(1+np.exp(-logits[:,:,0]))-y)*mask/12)[:,:,None]
        g=e@u.transpose(0,2,1)*(1-h*h)
        for k,d in enumerate([x.T@g,g.sum(1,keepdims=True),h.transpose(0,2,1)@e,e.sum(1,keepdims=True)]):
            m[k]=.9*m[k]+.1*d;v[k]=.999*v[k]+.001*d*d
            params[k]-=.03*m[k]/(1-.9**step)/(np.sqrt(v[k]/(1-.999**step))+1e-8)
def run(seed):
    r=np.random.default_rng(seed);out={}
    for fam in ['unknown174','two_pairs','random']:
        y=[]
        for _ in range(50):
            a,b,c,d=r.permutation(X.T)
            y.append({'unknown174':(a^b)|c,'two_pairs':(a&b)^(c|d),'random':r.integers(2,size=16)}[fam])
        y=np.array(y);mask=r.random(y.shape).argsort(1)<12
        net=neural(r,y,mask)
        def score(pred):
            ok=pred==y
            return [ok[mask].mean(),ok[~mask].mean(),ok.all(1).mean()]
        out[fam+'/net']=score(net)
        for xor in [False,True]:
            pred=[];unique=[];sizes=[]
            for z,m in zip(y,mask):
                cand,formula,n,size=search(pack(m),pack(z*m),xor)
                pred.append(((cand[0] if cand else 0)>>np.arange(16))&1)
                unique.append(len(cand)==1);sizes.append(size)
            out[fam+'/'+('xor' if xor else 'basic')]=score(np.array(pred))+[np.mean(unique),np.mean(sizes)]
    return out
if __name__=='__main__':
    raw=[run(i) for i in range(5)]
    avg={k:np.mean([row[k] for row in raw],0).tolist() for k in raw[0]}
    for k,v in avg.items():print(k,np.round(v,4))
    a,b,c,d=X.T
    examples=[search(65535,pack((a^b)|c),flag)[1:] for flag in (False,True)]
    print(examples)
    with open('native_cognition_175_results.json','w') as f:json.dump(dict(columns=['train','held_out','all_correct','unique_shortest_function','functions_seen'],full_examples=examples,mean=avg,raw=raw),f,indent=2)
