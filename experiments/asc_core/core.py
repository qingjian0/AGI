"""Bounded Chinese-to-Python policy. Run with OPENBLAS_NUM_THREADS=1."""
import numpy as np, tempfile, subprocess, sys, json, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
OPS=['+','-','*','max','min']
WORDS=['相加 求和 加法','相减 求差 减法','相乘 求积 乘法','最大值 较大值 取大','最小值 较小值 取小']
TEST=['把两个数加起来','计算两数之差','将两个整数乘起来','返回二者中更大的数','返回二者中更小的数']
HARD=['合计','前者扣除后者','两者的积','上界','下界']
VOC=sorted(set(''.join(WORDS)))
ACTIONS=['read','test','finish']+['write:'+x for x in OPS]
REPORT=['已完成加法','已完成减法','已完成乘法','已完成取大','已完成取小']
CH=sorted(set(''.join(REPORT)))
def features(text,state):
    return np.array([int(c in text) for c in VOC]+[3*int(i==state) for i in range(5)],float)
def train(seed):
    r=np.random.default_rng(seed)
    rows=[]
    for i,words in enumerate(WORDS):
        for word in words.split():
            for token in [word,*word]:
                for s,a in enumerate([0,3+i,1,3+i,2]):
                    rows.append((features(token,s),a,i))
    x,a,i=map(np.array,zip(*rows))
    y=np.concatenate([np.eye(8)[a]]+[np.eye(len(CH))[[CH.index(REPORT[j][p]) for j in i]] for p in range(5)],1)
    w=r.normal(0,.15,(x.shape[1],48));v=r.normal(0,.15,(48,y.shape[1]))
    for _ in range(600):
        h=np.tanh(x@w)
        d=h@v
        for z in np.split(d,[8+j*len(CH) for j in range(5)],axis=1):
            z[:]=np.exp(z-z.max(1,keepdims=True))
            z/=z.sum(1,keepdims=True)
        d=(d-y)/len(x)
        d[:,8:]*=.3
        w-=.45*x.T@((d@v.T)*(1-h*h))
        v-=.45*h.T@d
    return w,v
def predict(model,text,state,blocked=()):
    w,v=model
    z=np.tanh(features(text,state)@w)@v
    for j in blocked: z[j]=-np.inf
    return int(z[:8].argmax()),''.join(CH[j] for j in z[8:].reshape(5,-1).argmax(1))
def episode(model,text,i,inject,memory):
    import operator
    oracle=[operator.add,operator.sub,operator.mul,max,min][i]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); src=root/'solution.py'
        (root/'request.txt').write_text(text)
        tests=''.join(f'assert solve({a},{b})=={oracle(a,b)}\n' for a,b in itertools.product(range(-3,4),repeat=2))
        state=0; trace=[]; prompt=''
        failed=set(); last=None
        for _ in range(15):
            a,msg=predict(model,prompt,state,failed if memory else ())
            trace.append(ACTIONS[a])
            if a==0 and state==0:
                prompt=(root/'request.txt').read_text();state=1
            elif a>=3 and state in (1,3):
                last=a
                op=OPS[a-3]
                expr=f'{op}(a,b)' if a>=6 else f'a{op}b'
                if inject and state==1:expr='0'
                src.write_text('def solve(a,b): return '+expr+'\n')
                state=2
            elif a==1 and state==2:
                proc=subprocess.run([sys.executable,'-I','-S','-c',src.read_text()+tests],capture_output=True,timeout=3)
                if proc.returncode and src.read_text().strip().endswith("return "+(f"{op}(a,b)" if last>=6 else f"a{op}b")): failed.add(last)
                state=3 if proc.returncode else 4
            elif a==2 and state==4:
                if memory: msg=predict(model,WORDS[last-3].split()[0],4)[1]
                return trace,True,msg,msg==REPORT[i]
            else:break
        return trace,False,'',False
def worker(seed):
    model=train(seed)
    path=f'core-{seed}.npz'
    np.savez(path,w=model[0],v=model[1])
    with np.load(path) as data:
        loaded=data['w'],data['v']
        assert all(np.array_equal(a,b) for a,b in zip(model,loaded))
    out={}
    for name,texts in [('seen',[s.split()[0] for s in WORDS]),('new',TEST),('hard',HARD)]:
        for fault,memory in itertools.product(range(2),repeat=2):
            out[name+str(fault)+str(memory)]=[episode(loaded,t,i,fault,memory) for i,t in enumerate(texts)]
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool: runs=list(pool.map(worker,range(5)))
    for key in runs[0]:
        rows=[row for run in runs for row in run[key]]
        print(key,sum(x[1] for x in rows),sum(x[3] for x in rows),rows[0])
    Path('results.json').write_text(json.dumps(runs,ensure_ascii=False))
