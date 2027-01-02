"""Run from experiments/asc_core with Python 3.12."""
import base64
import json
from pathlib import Path
import sys
import torch
import hybrid_name as h


@torch.no_grad()
def load_model(local):
    h.LOCAL = local
    prefix = 'window' if local else 'hybrid'
    model = h.Hybrid().eval()
    raw = json.loads(Path(prefix+'-state.json').read_text())
    model.load_state_dict({
        k: torch.frombuffer(bytearray(base64.b64decode(raw[k])),
                            dtype=torch.float32).view_as(v)
        for k,v in model.state_dict().items()
    })
    return model, prefix


def extract(local):
    return checked_features(*load_model(local))


def checked_features(model, prefix):
    h.DATA = h.prepare()
    assert h.evaluate(model) == json.loads(Path(prefix+'-name.json').read_text())['runs'][0]
    return features_for(model, h.DATA)


@torch.no_grad()
def features_for(model, data):
    rows, sizes, c, x, _, labels = data
    n = sizes[0]
    hidden, s = model(c[n:], x[n:])
    state = hidden[None]
    tok = c.new_full((len(hidden),1),257)
    seq, lp = [], []
    for _ in range(32):
        z,state = model.gru(model.emb(tok),state)
        prob,tok = model.char(z).log_softmax(-1).max(-1)
        seq.append(tok)
        lp.append(prob)
    logp = torch.cat(lp,1)
    features, flags = [], []
    for i,ids in enumerate(torch.cat(seq,1).tolist()):
        _,names,_,gold,_ = rows[n+i]
        scores = s[i,1:1+len(names)]
        best = names[int(scores.argmax())]
        length = ids.index(h.EOS)+1 if h.EOS in ids else 32
        gen = bytes(ids[:length-1]) if h.EOS in ids else b''
        p = logp[i,:length]
        margin = s[i,0]-scores.max()
        gap = -scores.topk(2).values.diff().item() if len(names)>1 else 10.
        features.append([margin, gap, scores.softmax(0).max(), p.sum(),
                         p.mean(), p.min(), length, gen in names, len(names)])
        flags.append([best==gold, gen==gold, labels[n+i].item()==0, gen!=best])
    return torch.tensor(features), torch.tensor(flags).T, sizes[1:]


def fit(x, flags):
    copy,gen = flags[:2]
    mean,scale = x.mean(0),x.std(0).clamp_min(.01)
    # Fit 32 bootstrap replicas in one batched solve, intercept included.
    a = torch.cat([(x-mean)/scale,torch.ones(len(x),1)],1).double()
    valid = (copy ^ gen).nonzero().flatten()
    ids = valid[torch.randint(len(valid),(32,len(valid)),generator=torch.Generator().manual_seed(42))]
    X,y = a[ids],gen[ids].double().unsqueeze(-1)
    w = torch.zeros(32,a.size(1),1,dtype=torch.double)
    for _ in range(16):
        p = (X@w).sigmoid()
        grad = X.mT@(p-y)+2*w
        H = X.mT@(X*(p*(1-p)))+2*torch.eye(a.size(1))
        w -= torch.linalg.solve(H,grad)
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.squeeze(-1).tolist(),
                informative=len(valid),gen_wins=int((gen & ~copy).sum()))


def report(data, params):
    x,flags,sizes = data
    copy,gen,missing,different = flags
    a = (x-torch.tensor(params['mean']))/torch.tensor(params['scale'])
    w = torch.tensor(params['weights'])
    prob = (a@w[:,:-1].T+w[:,-1]).sigmoid().mean(1)
    routes = dict(copy=torch.zeros_like(copy), old=x[:,0]>0,
                  joint=x[:,0]+x[:,3]>0, calibrated=prob>.5,
                  conservative=prob>.8, oracle=gen & ~copy)
    def stats(mask):
        result = dict(n=int(mask.sum()))
        for name,route in routes.items():
            switch = route & mask & different
            win = int((switch & gen).sum())
            loss = int((switch & copy).sum())
            correct = int((copy & mask).sum())+win-loss
            assert correct == int((torch.where(route,gen,copy)&mask).sum())
            result[name] = [correct,int(switch.sum()),win,loss]
        return result
    i = torch.arange(len(x))
    t,f,e = sizes
    test = i>=t
    return {k:stats(m) for k,m in dict(fresh=test & (i<t+f),extra=i>=t+f,
            combined=test,missing=test & missing,present=test & ~missing).items()}


if __name__ == '__main__':
    torch.set_num_threads(1)
    path = Path('route-calibration.json')
    local = extract(True)
    t = local[2][0]
    replay = '--replay' in sys.argv
    params = json.loads(path.read_text())['params'] if replay else fit(local[0][:t],local[1][:,:t])
    result = dict(params=params,fields=['correct','changed','rescued','broken'],
                  window=report(local,params),full=report(extract(False),params))
    if replay:
        assert result == json.loads(path.read_text())
        print('replay passed')
    else:
        print(json.dumps(result))
