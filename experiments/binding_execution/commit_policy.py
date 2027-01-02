"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.commit_policy
Learn skip/sequential/snapshot by marginalizing actions consistent with a final
scalar. Restricted Python syntax and arithmetic supplied. No execution traces.
"""
import ast,json,random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

OPS=['always','flag','not','Lt','Gt','LtE','GtE','Eq','NotEq']
BODIES=['a=3; b=a+1','a,b=b,a','a=b+1; b=a-2','a,b=b+2,a-1']


def cond(node,env):
    if node is None: return 0,0
    if isinstance(node,ast.Name): return 1,int(env[node.id])
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Not):
        return 2,int(env[node.operand.id])
    assert isinstance(node,ast.Compare) and len(node.ops)==1
    return OPS.index(type(node.ops[0]).__name__),env[node.left.id]-env[node.comparators[0].id]


def value(node,env):
    if isinstance(node,ast.Constant): return node.value
    if isinstance(node,ast.Name): return env[node.id]
    assert isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub))
    x,y=value(node.left,env),value(node.right,env)
    return x+y if isinstance(node.op,ast.Add) else x-y


def parse(src):
    statements=ast.parse(src).body
    test=None
    if isinstance(statements[0],ast.If):
        assert len(statements)==1 and not statements[0].orelse
        test=statements[0].test
        statements=statements[0].body
    writes=[]
    parallel=False
    for stmt in statements:
        assert isinstance(stmt,ast.Assign)
        if len(stmt.targets)!=1: raise ValueError('chained assignment outside grammar')
        left=stmt.targets[0]
        if isinstance(left,ast.Tuple):
            assert len(statements)==1
            parallel=True
            writes.extend((k.id,v) for k,v in zip(left.elts,stmt.value.elts,strict=True))
        else:
            writes.extend((k.id,stmt.value) for k in stmt.targets)
    return test,parallel,writes


def apply(block,env,action):
    if action==0: return env.copy()
    out=env.copy()
    for key,rhs in block[2]:
        out[key]=value(rhs,out if action==1 else env)
    return out


def encode(block,env,mode):
    op,d=cond(block[0],env)
    # Difference sign is supplied in relational mode. Raw mode sees a scalar.
    tail=[float(d<0),float(d==0),float(d>0)] if mode!='raw' else [d/4,0,0]
    if mode=='scaled': tail=[d/(1+abs(d)),0,0]
    return [float(i==op) for i in range(len(OPS))]+[float(block[1])]+tail


def oracle(src,env):
    # Only internally constructed snippets from the fixed generator below.
    out=env.copy()
    exec(compile(src,'<controlled>','exec'),{'__builtins__':{}},out)
    return out


def examples(seed):
    rng=random.Random(seed)
    data=[]
    for pred in ('','flag','not flag','a<b','a>b','a<=b','a>=b','a==b','a!=b'):
        for body in BODIES:
            src=('if '+pred+': ' if pred else '')+body
            block=parse(src)
            for _ in range(48):
                a,b=rng.choices(range(7),k=2)
                env=dict(a=a,b=b,flag=rng.choice([True,False]))
                gold=oracle(src,env)
                candidates=[apply(block,env,i) for i in range(3)]
                def feedback(state):
                    return state['a']+state['b']
                mask=[feedback(out)==feedback(gold) for out in candidates]
                assert any(mask)
                data.append((block,env,mask))
    return data


def train(data,seed,mode):
    rng=np.random.default_rng(seed)
    x=np.array([encode(block,env,mode) for block,env,_ in data])
    allowed=np.array([mask for _,_,mask in data])
    if mode=='shuffle': rng.shuffle(allowed)
    p=[rng.normal(0,.3,(13,32)),np.zeros(32),rng.normal(0,.3,(32,3)),np.zeros(3)]
    m=[0]*4
    v=[0]*4
    for _ in range(800):
        idx=rng.integers(len(x),size=128)
        z=x[idx]
        w,b,u,c=p
        h=np.tanh(z@w+b)
        logits=h@u+c
        e=np.exp(logits-logits.max(1,keepdims=True))
        valid=e*allowed[idx]
        g=(e/e.sum(1,keepdims=True)-valid/valid.sum(1,keepdims=True))/len(z)
        dh=(g@u.T)*(1-h*h)
        for j,d in enumerate([z.T@dh,dh.sum(0),h.T@g,g.sum(0)]):
            m[j]=.9*m[j]+.1*d
            v[j]=.999*v[j]+.001*d*d
            p[j]-=.008*m[j]/(np.sqrt(v[j])+1e-8)
    return p


def policy(block,env,p,mode):
    if mode=='always': return 1
    if mode=='snapshot': return 2
    w,b,v,c=p
    return int((np.tanh(encode(block,env,mode)@w+b)@v+c).argmax())


def evaluate(seed,models):
    r=random.Random(seed+63000)
    results={}
    for panel in ('semicolon','tuple','flag','compare','chain8','chain32'):
        count={k:np.zeros(4,int) for k in models}
        for _ in range(96):
            a=r.randint(-300,300)
            b=r.choice([a,a+1,a-1,r.randint(-300,300)])
            sources=[]
            depth={'chain8':8,'chain32':32}.get(panel,1)
            for j in range(depth):
                sign=r.choice(['+','-'])
                n=r.randint(4,31)
                body=r.choice([f'left=right{sign}{n}; right=left+5',f'right=left{sign}{n}; left=right-7'])
                if panel=='tuple' or (depth>1 and r.random()<.45):
                    body=f'left,right=right{sign}{n},left+3'
                pred=''
                if panel=='flag': pred=r.choice(['gate','not gate'])
                if panel=='compare' or depth>1:
                    pred=r.choice(['gate','not gate']) if depth>1 and j%4==0 else 'left'+r.choice(['<','>','<=','>=','==','!='])+'right'
                sources.append(('if '+pred+': ' if pred else '')+body)
            blocks=list(map(parse,sources))
            src='\n'.join(sources)
            strict={key:True for key in models}
            for flag,x,y in ((True,a,b),(False,a,b),(True,b,a),(False,b,a)):
                inputs=dict(left=x,right=y,gate=flag)
                gold=oracle(src,inputs)
                for mode,p in models.items():
                    env=inputs.copy()
                    for block in blocks:
                        env=apply(block,env,policy(block,env,p,mode))
                    exact=env==gold
                    scalar=env['left']+env['right']==gold['left']+gold['right']
                    count[mode][:3]+=[exact,scalar,scalar and not exact]
                    strict[mode]&=exact
            for key in models: count[key][3]+=strict[key]
        results[panel]={k:v.tolist() for k,v in count.items()}
    return results


def worker(seed):
    data=examples(seed)
    models={k:train(data,seed,k) for k in ('raw','scaled','relation','shuffle')}
    scores=evaluate(seed,dict(models,always=None,snapshot=None))
    return dict(seed=seed,ambiguous=sum(sum(row[2])>1 for row in data),scores=scores,
                weights={k:[x.tolist() for x in p] for k,p in models.items()} if seed==11001 else None)


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        runs=list(pool.map(worker,range(11001,11009)))
    totals={s:{k:np.sum([r['scores'][s][k] for r in runs],0).tolist() for k in modes}
            for s,modes in runs[0]['scores'].items()}
    for k,v in totals.items(): print(k,v)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(
        fields=['exact_state','exact_sum','sum_only','all_four_states'],totals=totals,runs=runs)))
