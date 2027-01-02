"""CPU: OMP_NUM_THREADS=1 python hybrid_name.py > hybrid-name.json"""
import base64
from concurrent.futures import ProcessPoolExecutor
import json
import keyword
import multiprocessing as mp
from pathlib import Path
import re
import sys
import torch
from torch import nn
from route_transfer import FRESH
from source_transfer import read, tasks, TRAIN, TEST

EXTRA = 'fileinput getpass getopt html/parser http/cookies mailcap mailbox modulefinder poplib profile pstats py_compile runpy shelve stringprep tabnanny telnetlib timeit tkinter/font trace tracemalloc turtle urllib/request venv wsgiref/util xml/sax/saxutils zipimport'.split()
LOCAL = "--local" in sys.argv
PREFIX = "window" if LOCAL else "hybrid"
IDENT = re.compile(rb'[A-Za-z_]\w*')
EOS = 256


def candidates(l,r):
    # Only visible source, no symbol table or gold name.
    short = l[-192:]+b'\0'+r[:63]
    words = list(IDENT.finditer(l+b'\0'+r))
    occurrences = {}
    for m in words:
        if not keyword.iskeyword(m[0].decode()):
            occurrences.setdefault(m[0],[]).append(m.start())
    local = set(IDENT.findall(short))
    names = list(occurrences)
    x = []
    for name,loc in occurrences.items():
        d = min(abs(len(l)-i) for i in loc)
        regex = rb'(?<!\w)'+re.escape(name)+rb'(?!\w)'
        pre = l.split(b'\n    return ')[0]
        x.append([name in local, min(d/256,1), 1/(1+d), min(len(loc),10)/10,
                  name==b'self', name.isupper(), name.startswith(b'_'), len(name)/16,
                  bool(re.search(regex+rb'\s*=(?!=)',pre)),
                  bool(re.search(regex+rb'\s*\(',l)),
                  bool(re.search(rb'\.'+regex,l)),
                  bool(re.search(regex,l.rsplit(b'return ',1)[-1]+b' '+r)),
                  bool(re.search(regex,l.split(b'\n')[0])),
                  bool(re.search(rb'\bfor\s+'+regex,l)),
                  any(l[max(0,i-2):i]==l[-2:] for i in loc if i<len(l))])
    return names,x


def prepare():
    rows,seen,sizes = [],set(),[]
    for mods in (TRAIN,TEST,FRESH,EXTRA):
        start=len(rows)
        for m in mods:
            for l,r,n,y in tasks(read(m)):
                if (l,r) in seen or len(n)<2:
                    continue
                seen.add((l,r))
                names,x=candidates(l[-192:],r[:63]) if LOCAL else candidates(l,r)
                if not names:
                    names,x=[b""],[[0.]*15]
                context=list(l[-24:].rjust(24,b'\0')+r[:8].ljust(8,b'\0'))
                rows.append((context,names,x,y,y in l[-192:]+b'\0'+r[:63]))
        sizes.append(len(rows)-start)
    pad=nn.utils.rnn.pad_sequence
    return (rows,sizes,torch.tensor([r[0] for r in rows]),
            pad([torch.tensor(r[2],dtype=torch.float) for r in rows],batch_first=True,padding_value=-2),
            pad([torch.tensor(list(r[3])+[EOS]) for r in rows],batch_first=True,padding_value=-100),
            torch.tensor([r[1].index(r[3])+1 if r[3] in r[1] else 0 for r in rows]))


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(258,8)
        self.enc=nn.Sequential(nn.Linear(256,24),nn.Tanh())
        self.query=nn.Linear(24,24)
        self.key=nn.Linear(15,24)
        self.out=nn.Linear(24,1)
        self.generate=nn.Linear(24,1)
        self.gru=nn.GRU(8,24,batch_first=True)
        self.char=nn.Linear(24,257)

    def forward(self,c,x):
        h=self.enc(self.emb(c).flatten(1))
        score=self.out(torch.tanh(self.key(x)+self.query(h)[:,None])).squeeze(-1)
        return h,torch.cat([self.generate(h),score.masked_fill(x[:,:,0]<0,-1e6)],1)


@torch.no_grad()
def evaluate(model):
    rows,sizes,c,x,y,labels=DATA
    n=sizes[0]
    old={r[3] for r in rows[:n]}
    h,s=model(c[n:],x[n:])
    state=h.unsqueeze(0)
    tok=c.new_full((len(h),1),257)
    output=[]
    for _ in range(32):
        z,state=model.gru(model.emb(tok),state)
        tok=model.char(z).argmax(-1)
        output.append(tok)
    outputs=torch.cat(output,1).tolist()
    result=[]
    offset=0
    for count in sizes[1:]:
        stats={k:[0]*7 for k in ['all','absent','present','unseen']}
        for i in range(offset,offset+count):
            _,names,feat,gold,visible=rows[n+i]
            scores=s[i,1:len(names)+1]
            local=[j for j,f in enumerate(feat) if f[0]]
            gen=outputs[i]
            gen=bytes(gen[:gen.index(EOS)]) if EOS in gen else b''
            best=names[int(scores.argmax())]
            near=names[local[int(scores[local].argmax())]] if local else b''
            use_gen=bool(s[i,0]>scores.max())
            pred=gen if use_gen else best
            flags=[1,gold in names,near==gold,best==gold,gen==gold,use_gen,pred==gold]
            keys=['all','present' if visible else 'absent']
            if gold not in old:
                keys.append('unseen')
            for k in keys:
                stats[k]=[int(a+b) for a,b in zip(stats[k],flags)]
        result.append(stats)
        offset+=count
    return result


def train(seed):
    torch.manual_seed(seed)
    model=Hybrid()
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    rows,sizes,c,x,y,labels=DATA
    for ids in torch.randint(sizes[0],(600,32),generator=torch.Generator().manual_seed(900+seed)):
        batch=x[ids]
        batch=batch[:,:int((batch[:,:,0]>=0).sum(1).max())]
        h,s=model(c[ids],batch)
        target=y[ids]
        target=target[:,:int((target>=0).sum(1).max())]
        z,_=model.gru(model.emb(torch.cat([target.new_full((len(ids),1),257),target[:,:-1].clamp_min(0)],1)),h[None])
        loss=nn.functional.cross_entropy(s,labels[ids])+0.4*nn.functional.cross_entropy(model.char(z).transpose(1,2),target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if seed==0:
        Path(PREFIX+'-state.json').write_text(json.dumps({k:base64.b64encode(v.detach().numpy().tobytes()).decode() for k,v in model.state_dict().items()}))
    return evaluate(model)


if __name__=='__main__':
    torch.set_num_threads(1)
    DATA=prepare()
    if '--replay' in sys.argv:
        model=Hybrid()
        raw=json.loads(Path(PREFIX+'-state.json').read_text())
        model.load_state_dict({k:torch.frombuffer(bytearray(base64.b64decode(raw[k])),dtype=torch.float32).view_as(v) for k,v in model.state_dict().items()})
        assert evaluate(model)==json.loads(Path(PREFIX+'-name.json').read_text())['runs'][0]
        print('replay passed')
    else:
        with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
            runs=list(pool.map(train,range(8)))
        print(json.dumps(dict(sizes=DATA[1],torch=torch.__version__,fields=['n','available','local','full','generation','routed_to_generation','hybrid'],runs=runs)))
