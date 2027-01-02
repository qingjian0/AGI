"""Paired real-source retention and new formatting/long program stress."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from . import token_machine as tm
from .statement_roles import score,trace,MODULES
from .token_machine import se,np,Path,json


def worker(job):
    seed,aug=job
    se.TRAIN=TRAIN+(['control'] if aug else [])
    model=se.train(seed)
    w,b,v,c=model
    stats=Counter()
    for name in se.TEST+MODULES:
        rec,x,y,frames,_=se.DATA[name]
        roles=(np.tanh(x@w+b)@v+c).argmax(1)
        if name in MODULES:
            d,_=score(EVENTS[name],rec,roles)
            stats['read_ok']+=d['line']
            stats['reads']+=d['events']
        else:
            gold=se.edges(rec,y,frames)
            got=se.edges(rec,roles)
            stats['correct']+=len(gold.items()&got.items())
            stats['predicted']+=len(got)
            stats['gold']+=len(gold)
    for i in range(32):
        step=1+i%4
        src=('while pos <= end:\n'
             '    if pos != mid: xx, xy = xy - 3, xx + 7  # swap\n'
             '    if pos == mid: xy = xx + 1; xx = xy + 2\n'
             f'    pos = pos + {step}\n')
        env=dict(xx=i,xy=17,pos=-4,end=500,mid=116)
        gold=tm.oracle(src,env)
        with tm.patch.object(tm.ast,'parse',tm.blocked),tm.patch.object(tm.builtins,'exec',tm.blocked),tm.patch.object(tm.builtins,'eval',tm.blocked):
            program,failed=tm.decode(src,list(env),model)
            out=tm.execute(program,env.values())
        stats['long_strict']+=int(not failed and out==list(gold.values()))
        stats['long_fallback']+=int(out==list(gold.values()))
    return dict(stats)


if __name__=='__main__':
    se.DATA={k:tm.dataset(k) for k in se.TRAIN+se.TEST+MODULES}
    se.DATA.update(extra=tm.augmentation(),control=tm.control_training())
    TRAIN=se.TRAIN+['extra']
    EVENTS=trace()
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs=list(pool.map(worker,[(s,a) for a in (False,True) for s in range(9901,9909)]))
    for group in (runs[:8],runs[8:]): print(sum(map(Counter,group),Counter()))
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(original=runs[:8],adapted=runs[8:])))
