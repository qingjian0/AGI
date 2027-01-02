"""Run OMP_NUM_THREADS=1 python route_transfer.py > route-transfer.json (Linux)."""
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import torch
from torch import nn
from source_transfer import TRAIN, TEST, dataset

FRESH = """abc aifc asyncio/base_events bdb cProfile cgi codecs code compileall
concurrent/futures/_base ctypes email/header ftplib genericpath gettext hashlib
http/client http/server importlib/metadata json/encoder locale multiprocessing/pool
netrc pdb pkgutil pydoc sched smtplib token tomllib/_parser unittest/mock
xml/etree/ElementTree""".split()
MODES = ['byte','pair','word','joint','mean','gate']


class Router(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        width = 26 if mode == 'joint' else 14
        self.net = nn.Sequential(nn.Linear(width,24), nn.Tanh(), nn.Linear(24,1))
        self.gate = nn.Linear(26,3)

    def forward(self,x):
        if self.mode == 'joint':
            return self.net(x).squeeze(-1)
        views = torch.stack([torch.cat((x[..., :8],x[...,i:i+6]),-1)
                             for i in (8,14,20)],-2)
        scores = self.net(views).squeeze(-1)
        if self.mode == 'gate':
            return (scores*self.gate(x).softmax(-1)).sum(-1)
        if self.mode == 'mean':
            return scores.mean(-1)
        return scores[...,MODES.index(self.mode)]


def load():
    seen = set()
    groups = [dataset(mods,seen) for mods in (TRAIN,TEST,FRESH)]
    rows = sum(groups,[])
    x = nn.utils.rnn.pad_sequence([torch.tensor(r[1],dtype=torch.float32)
                                  for r in rows],batch_first=True)
    mask = torch.arange(x.size(1))[None,:] >= torch.tensor([len(r[1]) for r in rows])[:,None]
    return x,mask,torch.tensor([r[2] for r in rows]),list(map(len,groups))


def run(seed):
    x,mask,y,(n,t,f) = DATA
    out = {}
    batches = torch.randint(n,(400,64),generator=torch.Generator().manual_seed(seed+100))
    for mode in MODES:
        torch.manual_seed(seed)
        model = Router(mode)
        opt = torch.optim.AdamW(model.parameters(),lr=.01)
        for batch in batches:
            opt.zero_grad()
            scores = model(x[batch]).masked_fill(mask[batch],-1e9)
            nn.functional.cross_entropy(scores,y[batch]).backward()
            opt.step()
        with torch.no_grad():
            scores = model(x[n:]).masked_fill(mask[n:],-1e9)
            correct = scores.argmax(1)==y[n:]
            out[mode] = [int(correct[:t].sum()),int(correct[t:].sum())]
            if mode=='gate' and seed==0:
                out['state'] = {k:v.tolist() for k,v in model.state_dict().items()}
    return out


if __name__=='__main__':
    torch.set_num_threads(1)
    DATA = load()
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs = list(pool.map(run,range(16)))
    print(json.dumps(dict(torch=torch.__version__,sizes=DATA[-1],runs=runs)))
