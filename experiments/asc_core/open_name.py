"""Open identifier decoding on third-party source, without importing it."""
from importlib import metadata
from importlib.util import find_spec
import json
import keyword
from pathlib import Path
import sys
import torch
from candidate_rank import GROUPS, NEW, cr, h

PACKAGES = ['jinja2','packaging','networkx']


def examples(raw=False):
    seen = set()

    def add(group,data):
        for l,r,n,gold in h.tasks(data):
            if len(n)<2 or (l,r) in seen:
                continue
            seen.add((l,r))
            if group is None:
                continue
            if raw:
                yield group,l,r,gold
                continue
            names,x = h.candidates(l[-192:],r[:63])
            context = l[-24:].rjust(24,b'\0')+r[:8].ljust(8,b'\0')
            yield group,list(context),names or [b''],x or [[0.]*15],gold

    for mod in h.TRAIN+h.TEST+h.FRESH+h.EXTRA+NEW+sum(GROUPS.values(),[]):
        yield from add('cal' if mod in h.TEST else None,h.read(mod))
    for pkg in PACKAGES:
        root = Path(find_spec(pkg).origin).parent
        for file in sorted(root.rglob('*.py')):
            if 'tests' not in file.relative_to(root).parts and not file.name.startswith('test_'):
                yield from add(pkg,file.read_bytes())


def beam(model,state,width):
    # Keep finished sequences in the beam, charging EOS exactly once.
    b = len(state)
    ids = torch.arange(b)[:,None]
    seq = torch.full((b,1,1),257)
    score = torch.zeros(b,1)
    done = torch.zeros(b,1,dtype=torch.bool)
    state = state[:,None]
    for step in range(32):
        tok = seq[:,:,-1].reshape(-1,1)
        z,s = model.gru(model.emb(tok),state.reshape(1,-1,24))
        lp = model.char(z).reshape(b,-1,257).log_softmax(-1)
        lp[done] = -torch.inf
        lp[:,:,256].masked_fill_(done,0.)
        score,idx = (score[:,:,None]+lp).flatten(1).topk(width)
        parent,token = idx//257,idx%257
        state = s.reshape(b,-1,24)[ids,parent]
        seq = torch.cat([seq[ids,parent],token[:,:,None]],2)
        done = token==256
        if done.all():
            break
    result = []
    for paths,values in zip(seq.tolist(),score.tolist()):
        choices = []
        for path,value in zip(paths,values):
            if 256 in path:
                name = bytes(path[1:path.index(256)])
                if h.IDENT.fullmatch(name) and not keyword.iskeyword(name.decode()):
                    choices.append((name,value))
        result.append(choices)
    return result


@torch.inference_mode()
def collect(rows):
    model,_ = cr.load_model(True)
    pad = torch.nn.utils.rnn.pad_sequence
    out = []
    for start in range(0,len(rows),128):
        batch = rows[start:start+128]
        c = torch.tensor([r[1] for r in batch])
        x = pad([torch.tensor(r[3],dtype=torch.float) for r in batch],
                batch_first=True,padding_value=-2.)
        state,s = model(c,x)
        greedy,wide = [beam(model,state,k) for k in (1,5)]
        for i,(group,_,names,_,gold) in enumerate(batch):
            logits = s[i,1:len(names)+1]
            copy = names[int(logits.argmax())]
            margin = float(s[i,0]-logits.max())
            choices = []
            for paths in (greedy[i],wide[i]):
                outside = [(v,p) for v,p in paths if v not in names]
                v,p = outside[0] if outside else (None,-1e6)
                choices.append((v==gold,margin+p,any(a==gold for a,_ in outside)))
            out.append((group,gold not in names,copy==gold,choices))
    return out


def stats(rows,k,t):
    n = missing = copied = switched = fixed = broken = reachable = first = 0
    for _,absent,correct,choices in rows:
        hit,score,available = choices[k]
        n += 1
        missing += absent
        copied += correct
        reachable += available
        first += hit
        if score>t:
            switched += 1
            fixed += hit
            broken += correct
            assert not hit or absent
    return dict(n=n,missing=missing,copy=copied,reachable=reachable,first=first,
                switched=switched,fixed=fixed,broken=broken,correct=copied+fixed-broken)


def run():
    rows = collect(list(examples()))
    cal = [r for r in rows if r[0]=='cal']
    assert len(cal)==394
    output = dict(versions={p:metadata.version(p) for p in PACKAGES})
    for k,name in enumerate(['greedy','beam5']):
        grid = [(t,stats(cal,k,t)) for t in [1e6,4,2,1,0,-1,-2,-3,-4,-6,-8]]
        t,baseline = max(grid,key=lambda a:(a[1]['correct'],-a[1]['switched']))
        output[name] = dict(threshold=t,calibration=baseline,
            combined=stats([r for r in rows if r[0]!='cal'],k,t),
            projects={p:stats([r for r in rows if r[0]==p],k,t) for p in PACKAGES})
    return output


if __name__=='__main__':
    torch.set_num_threads(1)
    data = run()
    if '--replay' in sys.argv:
        assert data==json.loads(Path('open-name.json').read_text())
        print('replay passed')
    else:
        print(json.dumps(data,indent=2))
