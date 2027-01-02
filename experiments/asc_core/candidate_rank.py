"""Frozen full-context ASC candidate ranking, CPython 3.12.16."""
import json
from pathlib import Path
import sys

import torch
from checkpoint_route import NEW, cr, h

GROUPS = {
    'gui': """tkinter tkinter/ttk tkinter/dialog tkinter/commondialog
        tkinter/filedialog tkinter/messagebox tkinter/simpledialog tkinter/colorchooser
        tkinter/scrolledtext tkinter/dnd tkinter/tix idlelib/editor idlelib/pyshell
        idlelib/config idlelib/autocomplete idlelib/debugger idlelib/tree
        idlelib/pyparse idlelib/hyperparser idlelib/rpc idlelib/redirector""".split(),
    'other': """_collections_abc _strptime _pyio _compat_pickle _compression
        _pydatetime _threading_local _weakrefset _sitebuiltins _aix_support
        asyncio/selector_events asyncio/unix_events
        asyncio/sslproto asyncio/timeouts
        ctypes/util ctypes/wintypes dbm/dumb email/_policybase email/_encoded_words
        email/contentmanager email/headerregistry email/feedparser email/charset
        importlib/abc importlib/util importlib/_bootstrap importlib/_bootstrap_external
        importlib/resources/_common json/scanner multiprocessing/context
        multiprocessing/spawn multiprocessing/shared_memory multiprocessing/synchronize
        multiprocessing/reduction multiprocessing/util sqlite3/dbapi2
        sysconfig site rlcompleter
        pty
        tty
        xml/dom/minicompat xml/dom/pulldom xml/etree/ElementPath xml/sax/expatreader
        zoneinfo/_zoneinfo zoneinfo/_common""".split()
}


def examples():
    groups = dict(train=h.TRAIN, calibration=h.TEST,
                  previous=h.FRESH+h.EXTRA+NEW, **GROUPS)
    modules = sum(groups.values(), [])
    assert len(set(modules)) == len(modules)
    seen = set()
    for group,mods in groups.items():
        for module in mods:
            for l,r,n,gold in h.tasks(h.read(module)):
                if len(n)<2 or (l,r) in seen:
                    continue
                seen.add((l,r))
                if group in ('train','previous'):
                    continue
                names,x = h.candidates(l,r)
                context = l[-24:].rjust(24,b'\0')+r[:8].ljust(8,b'\0')
                yield group, module, list(context), names, x, gold


@torch.inference_mode()
def score(rows):
    model,_ = cr.load_model(False)
    pad = torch.nn.utils.rnn.pad_sequence
    scores = []
    for i in range(0,len(rows),64):
        batch = rows[i:i+64]
        c = torch.tensor([r[2] for r in batch])
        x = pad([torch.tensor(r[4],dtype=torch.float32) for r in batch],
                batch_first=True,padding_value=-2.)
        state,logits = model(c,x)
        order = logits[:,1:].argsort(descending=True,stable=True)[:,:8]
        pairs = [(j,k,batch[j][3][k]) for j,ids in enumerate(order.tolist())
                 for k in ids if k<len(batch[j][3])]
        ids = torch.tensor([j for j,k,name in pairs])
        target = pad([torch.tensor(list(name)+[256]) for _,_,name in pairs],
                     batch_first=True,padding_value=257)
        inp = torch.cat([target.new_full((len(target),1),257),target[:,:-1]],1)
        z,_ = model.gru(model.emb(inp),state[ids][None])
        lp = model.char(z).log_softmax(-1).gather(-1,target.clamp_max(256)[...,None]).squeeze(-1)
        total = lp.masked_fill(target==257,0).sum(1)
        out = [[] for _ in batch]
        for (j,k,name),p in zip(pairs,total.tolist()):
            out[j].append((float(logits[j,k+1]),p,p/(len(name)+1),name==batch[j][5]))
        scores.extend(out)
    return scores


def run():
    rows = list(examples())
    scored = score(rows)
    n = sum(r[0]=='calibration' for r in rows)
    assert n==394
    configs = {'copy':(1,0,0),'sum':(0,1,0),'mean':(0,0,1)}
    for a in (.01,.03,.1,.3,1,3):
        configs[f'copy_sum_{a}'] = (1,a,0)
        configs[f'copy_mean_{a}'] = (1,0,a)
    def predict(w):
        return [max(range(len(s)),key=lambda k:sum(a*b for a,b in zip(w,s[k]))) for s in scored]
    preds = {k:predict(w) for k,w in configs.items()}
    def stats(indices):
        result = dict(n=len(indices),top8=sum(any(v[3] for v in scored[i]) for i in indices))
        for key,choices in preds.items():
            correct = changed = fixed = broken = 0
            for i in indices:
                s,k = scored[i],choices[i]
                correct += s[k][3]
                changed += k!=0
                fixed += s[k][3] and k!=0
                broken += s[0][3] and k!=0
            result[key] = [correct,changed,fixed,broken]
        return result
    cal = stats(range(n))
    best = max(configs,key=lambda k:(cal[k][0],-cal[k][1]))
    reports = {g:stats([i for i,r in enumerate(rows) if r[0]==g]) for g in GROUPS}
    reports['combined'] = stats(range(n,len(rows)))
    return dict(fields=['correct','changed','fixed','broken'],modules=GROUPS,
                selected=best,calibration=cal,results=reports)


if __name__=='__main__':
    torch.set_num_threads(1)
    data = run()
    if '--replay' in sys.argv:
        assert data==json.loads(Path('candidate-rank.json').read_text())
        print('replay passed')
    else:
        print(json.dumps(data,indent=2))
