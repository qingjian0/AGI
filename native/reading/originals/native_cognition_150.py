"""Online prototypes + transition counts. Python 3, NumPy."""
import json
import numpy as np

class Memory:
    def __init__(self,threshold):
        self.threshold=threshold
        self.sums=np.empty((0,32))
        self.edges={}
    def match(self,x,write=False):
        if len(self.sums):
            sim=self.sums@x/np.linalg.norm(self.sums,axis=1)
            j=int(sim.argmax())
            if sim[j]>=self.threshold:
                if write:
                    self.sums[j]+=x
                return j
        if not write:
            return -1
        self.sums=np.vstack([self.sums,x])
        return len(self.sums)-1
    def learn(self,a,b):
        i=self.match(a,True)
        j=self.match(b,True)
        row=self.edges.setdefault(i,{})
        row[j]=row.get(j,0)+1
    def walk(self,i,k):
        for _ in range(k):
            row=self.edges.get(i)
            if not row:
                return -1
            i=max(row,key=row.get)
        return i

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def run(seed,noise,threshold):
    rng=np.random.default_rng(seed)
    centers=unit(rng.normal(size=(40,32)))
    def observe(idx):
        return unit(centers[idx]+noise*rng.normal(size=centers[idx].shape))
    order=rng.permutation(32)
    nxt=np.empty(32,int)
    nxt[order]=np.roll(order,-1)
    mem=Memory(threshold)
    for _ in range(8):
        for i in rng.permutation(32):
            mem.learn(observe(i),observe(nxt[i]))
    # Evaluation only: decode learned prototypes by nearest true center.
    decode=(unit(mem.sums)@centers[:32].T).argmax(1)
    ids=np.repeat(np.arange(40),8)
    matches=np.array([mem.match(a) for a in observe(ids)])
    known=matches[:256]
    result=dict(prototypes=len(decode),unknown_rejection=float((matches[256:]<0).mean()),
                known_rejection=float((known<0).mean()))
    truth=ids[:256]
    for k in range(9):
        if k in (0,1,8):
            pred=np.array([mem.walk(i,k) for i in known])
            result[str(k)]=float(((pred>=0)&(decode[pred]==truth)).mean())
        truth=nxt[truth]
    return result

if __name__=='__main__':
    data={}
    for noise in (.08,.16,.24):
        for threshold in (.35,.55,.75):
            rows=[run(s,noise,threshold) for s in range(30)]
            means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
            print(noise,threshold,*[round(x,4) for x in means.values()])
            data[f'{noise}_{threshold}']=dict(means=means,runs=rows)
    with open('native_cognition_150_results.json','w') as f:
        json.dump(dict(seeds=list(range(30)),data=data),f,indent=2)
