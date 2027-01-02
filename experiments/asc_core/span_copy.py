"""OMP_NUM_THREADS=1 python span_copy.py > span-copy.json (Linux, CPU)."""
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import re
import torch
from torch import nn
from byte_copy import corpus, GAP, PAD, END


def prepare():
    x,y,sizes = corpus()
    gold = [bytes(r[:r.index(END)]) for r in y.tolist()]
    labels = torch.zeros(len(x),2,x.size(1),dtype=torch.bool)
    spans = []
    for i,row in enumerate(x.tolist()):
        src = bytes(v if v<256 else 0 for v in row)
        spans.append([(m.start(),m.end()-1) for m in re.finditer(rb'[A-Za-z_]\w*',src)])
        for m in re.finditer(rb'(?='+re.escape(gold[i])+rb')',src):
            labels[i,0,m.start()] = labels[i,1,m.start()+len(gold[i])-1] = True
    return x,labels,gold,spans,sizes


class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(259,12,padding_idx=PAD)
        self.cnn = nn.Sequential(nn.Conv1d(13,24,5,padding=2),nn.ReLU(),
                                 nn.Conv1d(24,24,5,padding=2),nn.ReLU())
        self.head = nn.Sequential(nn.Conv1d(48,24,1),nn.Tanh(),nn.Conv1d(24,2,1))

    def forward(self,x):
        gap = x.eq(GAP).long().argmax(1)
        delta = torch.arange(x.size(1))[None,:]-gap[:,None]
        dist = delta.sign()*delta.abs().log1p()/5
        h = self.cnn(torch.cat([self.embed(x).transpose(1,2),dist[:,None]],1))
        context = h[torch.arange(len(x)),:,gap]
        return self.head(torch.cat([h,context[:,:,None].expand_as(h)],1)).masked_fill(x[:,None]>=256,-1e6)


@torch.no_grad()
def evaluate(model):
    x,labels,gold,spans,(n,t,f) = DATA
    old = set(gold[:n])
    logits = torch.cat([model(batch) for batch in x[n:].split(64)]).numpy()
    results = []
    for lo,hi in [(n,n+t),(n+t,n+t+f)]:
        counts = [[0]*6 for _ in range(2)]
        for i in range(lo,hi):
            a,b = logits[i-n]
            row = x[i].tolist()
            gap = row.index(GAP)
            def value(pair):
                l,r = pair
                return bytes(row[l:r+1])
            def score(pair):
                l,r = pair
                return a[l]+b[r]
            # best contiguous span on either side, no lexical filter
            pairs = []
            for start,end in [(0,gap),(gap+1,row.index(PAD) if PAD in row else len(row))]:
                left = start
                for right in range(start,end):
                    if a[right]>a[left]:
                        left = right
                    pairs.append((left,right))
            raw = value(max(pairs,key=score))
            lex = spans[i]
            word = value(max(lex,key=score)) if lex else b''
            prev = [p for p in lex if p[1]<gap and value(p)!=b'return']
            nearest = value(prev[-1]) if prev else b''
            flags = [1,int(labels[i,0].any()),any(value(p)==gold[i] for p in lex),
                     nearest==gold[i],raw==gold[i],word==gold[i]]
            for j in range(1+int(gold[i] not in old)):
                counts[j] = [int(u+v) for u,v in zip(counts[j],flags)]
        results.append(counts)
    return results


def run(seed):
    torch.manual_seed(seed)
    x,labels,_,_,sizes = DATA
    net = Pointer()
    opt = torch.optim.AdamW(net.parameters(),lr=.006)
    gen = torch.Generator().manual_seed(900+seed)
    for ids in torch.randint(sizes[0],(600,32),generator=gen):
        ids = ids[labels[ids,0].any(1)]
        if not len(ids):
            continue
        logp = net(x[ids]).log_softmax(-1)
        loss = -logp.masked_fill(~labels[ids],-1e6).logsumexp(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if seed==0:
        torch.save(net.state_dict(),'span-zero.pt')
    return evaluate(net)


if __name__=='__main__':
    torch.set_num_threads(1)
    DATA = prepare()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        runs = list(pool.map(run,range(4)))
    model = Pointer()
    model.load_state_dict(torch.load('span-zero.pt',weights_only=True))
    assert evaluate(model)==runs[0]
    print(json.dumps(dict(torch=torch.__version__,sizes=DATA[-1],fields=['n','present','lex_present','nearest','raw','lex'],runs=runs)))
