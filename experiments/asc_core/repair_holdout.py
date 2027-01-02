"""Two masked local loads in trusted path and rounding functions only."""
import _pydecimal, ntpath, posixpath
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
import torch
from route_transfer import Router, load
from source_transfer import features, tasks, read


@torch.no_grad()
def outcome(fn, args):
    try:
        return fn(*args)
    except Exception as exc:
        return type(exc).__name__


def evaluate(module, allowed, pool, hidden, model):
    groups = defaultdict(list)
    for left,right,names,gold in tasks(read(module.__spec__.name)):
        groups[left+gold+right].append((len(left),len(left)+len(gold),names,gold))
    rows = []
    for body,holes in groups.items():
        name = body.split(b'(')[0].split()[1].decode()
        if name not in allowed:
            continue
        ref = getattr(module,name)
        for first,second in itertools.combinations(sorted(holes),2):
            a,b,ns,g = first
            c,d,ms,h = second
            def score(left,right,options):
                return model(torch.tensor([features(left,right,v) for v in options],
                                          dtype=torch.float32)).tolist()
            s = score(body[:a],body[b:c]+b'__MASK__'+body[d:],ns)
            u = score(body[:a]+b'__MASK__'+body[b:c],body[d:],ms)
            candidates = []
            for i,j in itertools.product(range(len(ns)),range(len(ms))):
                env = vars(module).copy()
                exec(body[:a]+ns[i]+body[b:c]+ms[j]+body[d:]+b'\n',env)
                fn = env[name]
                candidates.append((s[i]+u[j],fn,[outcome(fn,p) for p in pool],ns[i]==g and ms[j]==h))
            ranked = sorted(candidates,key=lambda r:-r[0])
            def collisions(k):
                return sum(v*v for v in Counter(r[2][k] for r in ranked).values())
            active = min(range(len(pool)),key=collisions)
            survivors = [r for r in ranked if r[2][active]==ref(*pool[active])]
            def remaining(k):
                return sum(v*v for v in Counter(r[2][k] for r in survivors).values())
            follow = min(range(len(pool)),key=remaining)
            probes2 = [active,follow] if remaining(follow)<len(survivors)**2 else [active]
            row = dict(module=module.__spec__.name,name=name,active=active,count=len(ranked),probes=probes2)
            for mode,order,probes in [('first',ranked,[]),('zero',ranked,[0]),
                                      ('fixed',ranked,[1]),('adaptive',ranked,[active]),
                                      ('alphabetic',candidates,[active]),('two',ranked,probes2),
                                      ('fixed2',ranked,[1,2])]:
                valid = [r for r in order if all(r[2][p]==ref(*pool[p]) for p in probes)]
                _,fn,_,exact = valid[0]
                row[mode] = [int(all(outcome(fn,p)==ref(*p) for p in hidden)),int(exact),len(valid)]
            rows.append(row)
    return rows


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    report = json.loads(Path('route-transfer.json').read_text())
    run = report['runs'][0]
    model = Router('gate')
    model.load_state_dict({k:torch.tensor(v) for k,v in run['state'].items()})
    x,mask,y,(n,t,f) = load()
    ok = model(x[n:]).masked_fill(mask[n:],-1e9).argmax(1)==y[n:]
    assert [int(ok[:t].sum()),int(ok[t:].sum())]==run['gate']

    rng = random.Random(57123)
    probes = [('',), ('x',), ('/a/b',), ('D:/foo/',), ('//server/share/file',)]
    paths = [(rng.choice(['','X:','/','//share/'])+str(i)+rng.choice(['/a','/','/b/c','.py']),)
             for i in range(256)]
    rows = evaluate(ntpath,{'split','splitdrive'},probes,paths,model)
    rows += evaluate(posixpath,{'isabs','split','basename'},probes,paths,model)
    tests = [(0,1),(3,2),(7,4),(-9,2),(10,3)]
    held = [(rng.randint(-999,999),rng.randint(5,99)) for _ in range(256)]
    rows += evaluate(_pydecimal,{'_div_nearest'},tests,held,model)
    assert len(rows)==22
    return rows


if __name__=='__main__':
    print(json.dumps(check()))
