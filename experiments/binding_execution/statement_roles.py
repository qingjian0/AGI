"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.statement_roles
Extend static_edges with lexical statement context. No AST at inference.
Compare executed-line-only state to opcode-assisted state. CPython 3.12.
"""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import io,tokenize,sys,json
import numpy as np
from . import static_edges as se
from .dynamic_edges import opcodes
from .runtime_data import workloads

MODULES=['difflib','pprint','ipaddress','ast','tokenize']


def context(src,records):
    lines=src.splitlines()
    out={}
    depth=0
    pending=[]
    eq=[]
    def flush():
        for i,(pos,d) in pending:
            out[pos]=[d==0,d==1,d>1,any(j<i for j in eq),any(j>i for j in eq),
                      len(eq)>1,any(j==i+1 for j in eq),any(j==i-1 for j in eq)]
        pending.clear()
        eq.clear()
    for i,t in enumerate(tokenize.generate_tokens(io.StringIO(src).readline)):
        s=t.string
        if s in ('(','[','{'): depth+=1
        if s in (')',']','}'): depth-=1
        if t.type==tokenize.NAME:
            line,col=t.start
            pending.append((i,((line,len(lines[line-1][:col].encode())),depth)))
        if s=='=' and depth==0: eq.append(i)
        if t.type==tokenize.NEWLINE or (s==';' and depth==0): flush()
    flush()
    return np.array([out[row[0]] for row in records],float)


def dataset(name):
    rec,x,y,frames,digest=se.dataset(name)
    src=(se.ROOT/(name+'.py')).read_text()
    return rec,np.column_stack((x,context(src,rec))),y,frames,digest


def trace():
    # Capture once. The line predictor receives frame-local line events only.
    events=defaultdict(list)
    def attach(frame,event,arg):
        if event!='call' or frame.f_globals.get('__name__')!=name: return None
        events[name].append(block:=[])
        frame.f_trace_opcodes=True
        table=opcodes(frame.f_code)
        def hook(f,ev,arg):
            if ev=='line': block.append(('line',f.f_lineno,None))
            elif ev=='exception': block.append(('reset',None,None))
            elif ev=='opcode':
                row=table.get(f.f_lasti)
                if row and row[0] in ('DELETE_FAST','LOAD_FAST_AND_CLEAR','LOAD_FAST','LOAD_FAST_CHECK','STORE_FAST'):
                    block.append(row)
            return hook
        return hook
    previous=sys.gettrace()
    for _,mod,call in workloads():
        name=mod.__name__
        if name not in MODULES: continue
        try:
            sys.settrace(attach)
            call()
        finally:
            sys.settrace(previous)
    return events


def score(blocks,rec,roles):
    tags={pos:(name,role) for (pos,name,*_),role in zip(rec,roles)}
    writes=defaultdict(list)
    for pos,(name,role) in tags.items():
        if role==2: writes[pos[0]].append((name,pos))
    count=Counter()
    misses=Counter()
    for block in blocks:
        gold,mem,byline={},{},{}
        prev=None
        for op,key,pos in block:
            if op=='line':
                if prev is not None: byline.update(writes[prev])
                prev=key
                continue
            if op=='reset':
                gold.clear()
                mem.clear()
                continue
            if op in ('DELETE_FAST','LOAD_FAST_AND_CLEAR'):
                gold.pop(key,None)
                mem.pop(key,None)
                continue
            token,role=tags.get(pos,(None,0))
            if op!='STORE_FAST' and key in gold:
                count['events']+=1
                read=role in (1,4)
                ok=read and mem.get(token)==gold[key]
                count['opcode']+=int(ok)
                count['line']+=int(read and byline.get(token)==gold[key])
                if not ok: misses[str((key,gold[key],pos))]+=1
            if role==2: mem[token]=pos
            if op=='STORE_FAST': gold[key]=pos
    return dict(count),misses.most_common(3)


def augmentation():
    import random
    r=random.Random(62401)
    lines=[]
    for _ in range(600):
        size=r.randint(1,6)
        left=', '.join('v'+str(i) for i in range(size))
        right=r.choice(['[]','{}','0','obj.value','f(a, b)','(a, b)','src'])
        mid=r.choice(['','alias = ','obj.key = ','alias = other = '])
        if r.randrange(2): left='obj.slot = '+left
        lines.append(left+' = '+mid+right)
        lines.append('consume('+left.split(' = ')[-1]+', name=alias)')
    src='\n'.join(lines)
    records,x=se.features(src)
    gold,frames=se.labels(src)
    y=np.array([gold.get(rec[0],0) for rec in records])
    return records,np.column_stack((x,context(src,records))),y,frames,None


def run(job):
    seed,extended=job
    se.DATA=NEW if extended else OLD
    if extended==2: se.DATA={**NEW,'extra':AUG}
    original=se.TRAIN
    if extended==2: se.TRAIN=original+['extra']
    w,b,v,c=se.train(seed)
    se.TRAIN=original
    stats={}
    total=np.zeros(5,int)
    for name in se.TEST+MODULES:
        rec,x,y,frames,_=se.DATA[name]
        roles=(np.tanh(x@w+b)@v+c).argmax(1)
        if name in MODULES:
            stats[name]=score(EVENTS[name],rec,roles)
        else:
            pred=se.edges(rec,roles)
            gold=se.edges(rec,y,frames)
            total+=[sum(roles==y),len(y),len(pred.items()&gold.items()),len(pred),len(gold)]
    return dict(seed=seed,extended=extended,static=total.tolist(),dynamic=stats)


if __name__=='__main__':
    NEW={k:dataset(k) for k in se.TRAIN+se.TEST+MODULES}
    OLD={k:(rec,x[:,:-8].copy(),y,f,d) for k,(rec,x,y,f,d) in NEW.items()}
    AUG=augmentation()
    EVENTS=trace()
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs=list(pool.map(run,[(s,e) for s in range(9901,9909) for e in (0,1,2)]))
    for r in runs:
        totals=sum((Counter(v[0]) for v in r['dynamic'].values()),Counter())
        print(r['seed'],r['extended'],r['static'],totals)
    assert sum(v[0]['opcode'] for v in runs[0]['dynamic'].values())==121966
    se.Path(__file__).with_suffix('.json').write_text(json.dumps(dict(runs=runs,hashes={k:v[-1] for k,v in NEW.items()})))
