"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.token_machine
Restricted integer programs. Lexer, fixed input slots, arithmetic, delimiters
and loop back edge are given. No AST, bytecode or interpreter during inference.
"""
import ast,builtins,io,json,random,tokenize
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from .statement_roles import se,context,dataset,augmentation
from .runtime_rank import compare,forward
from .commit_policy import oracle

ROOT=Path(__file__).parent
POINTER=[np.array(a) for a in json.loads((ROOT/'runtime_weights.json').read_text())['margin']]
POLICY=[np.array(a) for a in json.loads((ROOT/'commit_policy.json').read_text())['runs'][0]['weights']['scaled']]
SYMBOLS=['','flag','not','<','>','<=','>=','==','!=']


def address(keys):
    n=len(keys)
    x=np.zeros((n,n,17))
    for i,q in enumerate(keys):
        x[i,:,:8]=[compare(q,k) for k in keys]
    x[:,:,8]=np.log1p(np.arange(n))/3
    x[:,:,9:]=x[:,:,:8]>0
    return dict(zip(keys,forward(x,POINTER)[1].argmax(1)))


def decode(src,keys,model,exact=False):
    rec,x=se.features(src)
    w,b,v,c=model
    roles=(np.tanh(np.column_stack((x,context(src,rec)))@w+b)@v+c).argmax(1)
    tags={p:r for (p,*_),r in zip(rec,roles)}
    slots=dict(zip(keys,range(len(keys)))) if exact else address(keys)
    lines=[]
    current=[]
    depth=0
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type==tokenize.INDENT: depth+=1
        elif t.type==tokenize.DEDENT: depth-=1
        elif t.type==tokenize.NEWLINE:
            lines.append((depth,current))
            current=[]
        elif t.type not in (tokenize.ENDMARKER,tokenize.NL,tokenize.COMMENT):
            current.append((t.string,tags.get(t.start)))
    def slot(t,write=False):
        if model_roles and t[1]!=(2 if write else 1):
            raise ValueError('role')
        return slots[t[0]]
    def predicate(tokens):
        if not tokens: return 0,0,0
        if len(tokens)==1: return 1,slot(tokens[0]),0
        if len(tokens)==2 and tokens[0][0]=='not': return 2,slot(tokens[1]),0
        if len(tokens)!=3: raise ValueError('guard')
        return SYMBOLS.index(tokens[1][0]),slot(tokens[0]),slot(tokens[2])
    def split(tokens,s):
        result=[[]]
        for t in tokens:
            if t[0]==s: result.append([])
            else: result[-1].append(t)
        return result
    def atom(t):
        return (None,int(t[0])) if t[0].isdigit() else (slot(t),0)
    def expr(ts):
        if len(ts)==1: return atom(ts[0]),0,(None,0)
        if len(ts)!=3 or ts[1][0] not in ('+','-'): raise ValueError('expression')
        return atom(ts[0]),1 if ts[1][0]=='+' else -1,atom(ts[2])
    def program():
        loop=None
        blocks=[]
        for depth,tokens in lines:
            test=(0,0,0)
            if tokens[0][0] in ('if','while'):
                head,tokens=split(tokens,':')
                test=predicate(head[1:])
                if head[0][0]=='while':
                    if depth or blocks or loop or tokens: raise ValueError('loop')
                    loop=test
                    continue
            if depth!=int(loop is not None): raise ValueError('indent')
            writes=[]
            parallel=False
            groups=split(tokens,';')
            for group in groups:
                left,right=split(group,'=')
                targets=split(left,',')
                if len(targets)>1:
                    if len(groups)>1: raise ValueError('mixed')
                    parallel=True
                for dest,rhs in zip(targets,split(right,','),strict=True):
                    if len(dest)!=1: raise ValueError('target')
                    writes.append((slot(dest[0],True),expr(rhs)))
            blocks.append((test,parallel,writes))
        return loop,blocks
    model_roles=True
    try: return program(),False
    except ValueError as err:
        if str(err)!='role': raise
        model_roles=False
        return program(),True


def decide(test,parallel,state):
    op,i,j=test
    d=0 if not op else state[i] if op<3 else state[i]-state[j]
    x=np.zeros(13)
    x[op]=1
    x[9]=parallel
    x[10]=d/(1+abs(d))
    w,b,v,c=POLICY
    return int((np.tanh(x@w+b)@v+c).argmax())


def execute(program,inputs,blind=False):
    loop,blocks=program
    state=list(inputs)
    for step in range(1025):
        if loop and decide(loop,False,state)==0: return state
        for test,parallel,writes in blocks:
            action=1 if blind else decide(test,parallel,state)
            if not action: continue
            old=state.copy() if action==2 else state
            for dest,((i,a),sign,(j,b)) in writes:
                state[dest]=(a if i is None else old[i])+sign*(b if j is None else old[j])
        if not loop: return state
    return None


def cases(seed):
    r=random.Random(seed)
    for panel in ('inline','swap','chain','loop','aliases'):
        for i in range(48):
            keys=['left','right','idx','end','pivot','flag']
            if panel=='aliases': keys=['key_a','key_c','key_e','key_i','key_q','key_s']
            a,b,j,n,k,f=keys
            v=r.randint(1,20)
            step=r.choice([1,2,5,9])
            src=f'if {f}: {a}={b}+{v}; {b}={a}-3'
            if panel=='swap': src=f'if not {f}: {a},{b}={b}+{v},{a}-2'
            if panel=='chain':
                src='\n'.join(r.choice([src,f'if {a}<{b}: {a},{b}={b},{a}+2',f'{b}={a}+1; {a}={b}+2']) for _ in range(16))
            if panel in ('loop','aliases'):
                src=(f'while {j} < {n}:\n    if {j} < {k}: {a}={b}+{v}; {b}={a}-3\n'
                     f'    if {j} >= {k}: {a},{b}={b}+4,{a}-1\n    {j}={j}+{step}')
            vals=[r.randint(-100,100),r.randint(-100,100),0,r.randint(0,256),r.randint(1,200),bool(i%2)]
            env=dict(zip(keys,vals))
            r.shuffle(keys)
            gold=oracle(src,env)
            yield panel,src,keys,[env[q] for q in keys],[gold[q] for q in keys]


def blocked(*args,**kwargs):
    raise RuntimeError('interpreter entry used during inference')


def control_training():
    # Distinct names, constants and training grammar, no evaluated programs.
    r=random.Random(6087)
    lines=[]
    for _ in range(1500):
        a,b,c,d=r.sample(['alpha','beta','gamma','delta','eta'],4)
        condition=r.choice([c,'not '+c,c+r.choice(['==','!=','<=','>=','<','>'])+d])
        term=lambda: r.choice([a,b,c,d])+r.choice(['+','-'])+str(r.randint(31,49))
        body=r.choice([f'{a}={term()}',f'{b},{a}={term()},{term()}',
                       f'{a}={term()}; {b}={term()}',f'{a},{b}={b},{a}'])
        lines.append(r.choice([body,'if '+condition+': '+body,
                     'while '+condition+':\n    '+body]))
    src='\n'.join(lines)
    rec,x=se.features(src)
    gold,frames=se.labels(src)
    y=np.array([gold.get(row[0],0) for row in rec])
    return rec,np.column_stack((x,context(src,rec))),y,frames,None


def worker(job):
    seed,aug=job
    se.TRAIN=ORIGINAL+(['control'] if aug else [])
    model=se.train(seed)
    tests=list(cases(seed+10000))
    stats={}
    with patch.object(ast,'parse',blocked),patch.object(builtins,'eval',blocked),patch.object(builtins,'exec',blocked):
        for panel,src,keys,vals,gold in tests:
            program,failed=decode(src,keys,model)
            direct,_=decode(src,keys,model,True)
            output=execute(program,vals)
            row=[1,not failed and output==gold,output==gold,execute(direct,vals)==gold,
                 execute(program,vals,True)==gold,failed,program!=direct]
            stats[panel]=stats.get(panel,np.zeros(len(row),int))+np.array(row,int)
    return {k:v.tolist() for k,v in stats.items()}


if __name__=='__main__':
    se.DATA={k:dataset(k) for k in se.TRAIN}
    se.DATA['extra']=augmentation()
    se.TRAIN=se.TRAIN+['extra']
    ORIGINAL=se.TRAIN
    se.DATA['control']=control_training()
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs=list(pool.map(worker,[(s,a) for a in (False,True) for s in range(9901,9909)]))
    totals={mode:{k:np.sum([r[k] for r in group],0).tolist() for k in group[0]} for mode,group in [('original',runs[:8]),('adapted',runs[8:])]}
    print(totals)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(
        fields=['n','strict','fallback','direct_with_fallback','always_write','role_conflicts','address_conflicts'],
        totals=totals,runs=runs)))
