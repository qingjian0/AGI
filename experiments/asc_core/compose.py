"""Run OPENBLAS_NUM_THREADS=1 python compose.py beside core.py."""
import ast, itertools, operator, random, json, tempfile, subprocess, sys
from core import train, features, TEST, HARD, np, Path, ProcessPoolExecutor
from heapq import nlargest

def source(seq):
    node=ast.Name('x0',ast.Load())
    for i,k in enumerate(seq,1):
        right=ast.Name(f'x{i}',ast.Load())
        if k<3:
            node=ast.BinOp(node,(ast.Add,ast.Sub,ast.Mult)[k](),right)
        else:
            node=ast.Call(ast.Name(('max','min')[k-3],ast.Load()),[node,right],[])
    args=','.join(f'x{i}' for i in range(len(seq)+1))
    return f'def solve({args}): return {ast.unparse(node)}\n'

def reference(seq,x):
    y=x[0]
    for k,b in zip(seq,x[1:]):
        y=(operator.add,operator.sub,operator.mul,max,min)[k](y,b)
    return y

def rank(model,prompt,width,memory):
    w,v=model
    beam=[(0.,())]
    for clause in prompt.split('；'):
        scores=(np.tanh(features(clause,1)@w)@v)[3:8]
        if clause in memory: scores[memory[clause]]+=20
        beam=nlargest(width,((s+float(z),seq+(k,)) for s,seq in beam
                              for k,z in enumerate(scores)))
    return [seq for _,seq in beam]

def worker(seed):
    model=train(seed)
    r=random.Random(700+seed)
    stats={}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for length,use in itertools.product((2,3,5,8),(False,True)):
            r=random.Random(700+seed+length*100)
            for label,words in [('new',TEST),('hard',HARD)]:
                rows=[]
                memory={}
                for n in range(100):
                    target=tuple(r.randrange(5) for _ in range(length))
                    prompt='；'.join(words[k] for k in target)
                    xs=[tuple(r.randint(-5,5) for _ in range(length+1)) for _ in range(48)]
                    examples=[(x,reference(target,x)) for x in xs[:8]]
                    held=[(x,reference(target,x)) for x in xs[8:] if x not in xs[:8]]
                    candidates=rank(model,prompt,32,memory)
                    picked=None
                    for j,seq in enumerate(candidates,1):
                        ns={}
                        exec(source(seq),ns)
                        if all(ns['solve'](*x)==y for x,y in examples):
                            picked=seq
                            break
                    if use and picked is not None:
                        memory.update(zip(prompt.split("；"),picked))
                    rows.append((candidates[0]==target,picked==target,
                                 picked is not None and all(ns['solve'](*x)==y for x,y in held),j))
                    if n==0:
                        # Exercise disk and subprocess independently of the in-memory evaluator.
                        code=source(picked or candidates[0])
                        (root/'solution.py').write_text(code)
                        tests='from solution import solve\n'+''.join(f'assert solve(*{x})=={y}\n' for x,y in held)
                        (root/'check.py').write_text(tests)
                        result=subprocess.run([sys.executable,'-B','-S','check.py'],cwd=root,capture_output=True,timeout=5)
                        assert (result.returncode==0)==all(reference(picked or candidates[0],x)==y for x,y in held)
                stats[label+str(length)+("-memory" if use else "")]=np.mean(rows,axis=0).tolist()
    return stats
if __name__=='__main__':
    with ProcessPoolExecutor(5) as p:
        runs=list(p.map(worker,range(5)))
    for k in runs[0]:print(k,np.mean([s[k] for s in runs],axis=0))
    Path('compose-results.json').write_text(json.dumps(runs,indent=2))
