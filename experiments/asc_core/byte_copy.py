"""Run OMP_NUM_THREADS=1 python byte_copy.py > byte-copy.json (Linux)."""
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import torch
from torch import nn
from route_transfer import FRESH
from source_transfer import TRAIN, TEST, tasks, read

END, GAP, PAD = 256,257,258


def corpus():
    seen, rows, sizes = set(), [], []
    for mods in (TRAIN,TEST,FRESH):
        start = len(rows)
        for mod in mods:
            for l,r,n,y in tasks(read(mod)):
                if len(n)<2 or (l,r) in seen:
                    continue
                seen.add((l,r))
                rows.append((list(l[-192:])+[GAP]+list(r[:63]),list(y)+[END]))
        sizes.append(len(rows)-start)
    def pad(i,fill):
        return nn.utils.rnn.pad_sequence([torch.tensor(row[i]) for row in rows],batch_first=True,padding_value=fill)
    return pad(0,PAD),pad(1,-100),sizes


class ByteNet(nn.Module):
    def __init__(self,copy):
        super().__init__()
        self.copy=copy
        self.emb=nn.Embedding(259,24,padding_idx=PAD)
        self.conv=nn.Sequential(nn.Conv1d(24,32,5,padding=2),nn.ReLU(),nn.Conv1d(32,32,5,padding=2))
        self.rnn=nn.GRU(24,32,batch_first=True)
        self.head=nn.Linear(32,257)
        self.mix=nn.Linear(32,1)

    def encode(self,x):
        h=self.conv(self.emb(x).transpose(1,2)).transpose(1,2)
        gap=x.eq(GAP).long().argmax(1)
        init=h[torch.arange(len(x)),gap]+h.masked_fill((x==PAD).unsqueeze(-1),-1e6).amax(1)
        return h,init.unsqueeze(0)

    def step(self,x,h,state,tokens):
        z,state=self.rnn(self.emb(tokens),state)
        p=self.head(z).softmax(-1)
        if self.copy:
            scores=(z@h.transpose(1,2))/5.66
            att=scores.masked_fill((x>=END)[:,None,:],-1e6).softmax(-1)
            q=torch.zeros_like(p).scatter_add_(2,x.clamp_max(END)[:,None,:].expand_as(att),att)
            p=torch.lerp(p,q,self.mix(z).sigmoid())
        return p,state

    @torch.no_grad()
    def predict(self,x):
        h,s=self.encode(x)
        token=x.new_full((len(x),1),GAP)
        out=[]
        for _ in range(32):
            p,s=self.step(x,h,s,token)
            token=p.argmax(-1)
            out.append(token)
        return torch.cat(out,1)


def run(job):
    seed,copy=job
    torch.manual_seed(seed)
    x,y,(n,t,f)=DATA
    net=ByteNet(copy)
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    batches=torch.randint(n,(600,32),generator=torch.Generator().manual_seed(900+seed))
    for ids in batches:
        a,b=x[ids],y[ids]
        b=b[:,:int((b>=0).sum(1).max())]
        inp=torch.cat([b.new_full((len(b),1),GAP),b[:,:-1].clamp_min(0)],1)
        h,s=net.encode(a)
        p,_=net.step(a,h,s,inp)
        loss=nn.functional.nll_loss(p.clamp_min(1e-12).log().transpose(1,2),b)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    def decoded(row):
        return tuple(row[:row.index(END)+1]) if END in row else ()
    names=[decoded(r) for r in y.tolist()]
    old=set(names[:n])
    def score(lo,hi):
        pred=torch.cat([net.predict(a) for a in x[lo:hi].split(64)])
        pairs=[(decoded(r)==gold,gold not in old) for r,gold in zip(pred.tolist(),names[lo:hi])]
        return [len(pairs),sum(a for a,b in pairs),sum(b for a,b in pairs),sum(a and b for a,b in pairs)]
    return dict(seed=seed,copy=copy,test=score(n,n+t),fresh=score(n+t,n+t+f))


if __name__=='__main__':
    torch.set_num_threads(1)
    DATA=corpus()
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs=list(pool.map(run,[(s,c) for s in range(4) for c in (False,True)]))
    print(json.dumps(dict(torch=torch.__version__,sizes=DATA[-1],runs=runs)))
