"""Time complete CPU candidate retrieval and scoring from parsed contexts."""
import json
from pathlib import Path
import sys
from time import perf_counter
import torch
from open_name import examples, PACKAGES, cr, h


@torch.inference_mode()
def predict(row, width, model):
    _,l,r,_ = row
    names,x = h.candidates(l[-width:],r[:63])
    if not names:
        return b'', [], 1e6
    ctx = list(l[-24:].rjust(24,b'\0')+r[:8].ljust(8,b'\0'))
    _,scores = model(torch.tensor([ctx]),torch.tensor([x],dtype=torch.float32))
    s = scores[0,1:]
    return names[int(s.argmax())],names,float(scores[0,0]-s.max())


def evaluate(rows, policy, base):
    results = []
    start = perf_counter()
    for row in rows:
        pred,names,expanded = policy(row)
        results.append((pred,names,expanded))
    elapsed = perf_counter()-start
    def stats(group):
        d = dict(n=0,correct=0,missing=0,fixed=0,broken=0,expanded=0,changed=0)
        for row,old,(pred,names,expanded) in zip(rows,base,results):
            pkg,_,_,gold = row
            if group and group!=pkg:
                continue
            d['n'] += 1
            d['correct'] += pred==gold
            d['missing'] += gold not in names
            d['fixed'] += old!=gold and pred==gold
            d['broken'] += old==gold and pred!=gold
            d['expanded'] += expanded
            d['changed'] += old!=pred
        return d
    return dict(total=stats(None),projects={p:stats(p) for p in PACKAGES}),round(elapsed,3)


def run():
    local,_ = cr.load_model(True)
    full,_ = cr.load_model(False)
    data = list(examples(raw=True))
    cal = [r for r in data if r[0]=='cal']
    rows = [r for r in data if r[0]!='cal']
    assert (len(cal),len(rows))==(394,3142)
    def fixed(width,model):
        return lambda row: (*predict(row,width,model)[:2],False)

    # No benefit from fetching a longer prefix if all of it is already visible.
    pairs = [(predict(r,192,local),predict(r,1536,full),r) for r in cal]
    def tune(t):
        switches = [a[2]>t and len(r[1])>192 for a,b,r in pairs]
        correct = sum((b if flag else a)[0]==r[3] for (a,b,r),flag in zip(pairs,switches))
        return correct,-sum(switches)
    grid = [-1e6,-6,-4,-3,-2,-1,0,1,2,4,1e6]
    threshold = max(grid,key=tune)
    def adaptive(row):
        pred,names,margin = predict(row,192,local)
        if len(row[1])>192 and margin>threshold:
            return (*predict(row,1536,full)[:2],True)
        return pred,names,False

    base = [predict(r,192,local)[0] for r in rows]
    output = dict(threshold=threshold,calibration=[[t,*tune(t)] for t in grid])
    times = {}
    policies = {'local192':fixed(192,local),'adaptive':adaptive,
                **{f'full{w}':fixed(w,full) for w in (192,384,768,1536)}}
    for name,policy in policies.items():
        output[name],times[name] = evaluate(rows,policy,base)
        print(name,output[name]['total'],times[name],file=sys.stderr,flush=True)
    assert output['local192']['total']['correct']==1057
    assert [output[f'full{w}']['total']['missing'] for w in (192,384,768,1536)]==[560,275,108,25]
    return dict(metrics=output,seconds=times)


if __name__=='__main__':
    torch.set_num_threads(1)
    result = run()
    if '--replay' in sys.argv:
        assert result['metrics']==json.loads(Path('adaptive-window.json').read_text())['metrics']
        print('replay passed')
    else:
        print(json.dumps(result,indent=2))
