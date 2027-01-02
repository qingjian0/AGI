"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.static_edges
Static textual dependencies. AST used only to provide role and scope labels.
No execution, control-flow, class namespace or comprehension semantics.
"""
import ast,io,tokenize,keyword,sysconfig,hashlib,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

TRAIN='argparse dataclasses inspect pathlib statistics tarfile textwrap calendar fractions'.split()
TEST='configparser csv doctest gettext optparse pickle shlex shutil tempfile unittest/case'.split()
ROOT=Path(sysconfig.get_path('stdlib'))
VOC=['NAME','LITERAL','NL','OTHER','(',')','[',']','{','}',',',':','.','=','+=','-=','*','**','@','+','-','/','==','->',*keyword.kwlist]
WIDTH=len(VOC)
# roles: irrelevant, read, write, argument, direct call


def labels(source):
    out={}
    frames={}
    class Visitor(ast.NodeVisitor):
        frame=0

        def mark(self,node,role):
            pos=(node.lineno,node.col_offset)
            out[pos]=role
            frames[pos]=self.frame

        def visit_FunctionDef(self,node):
            previous=self.frame
            self.frame=node.lineno
            self.generic_visit(node)
            self.frame=previous
        visit_AsyncFunctionDef=visit_FunctionDef

        def visit_arg(self,node):
            self.mark(node,3)
            self.generic_visit(node)

        def visit_Name(self,node):
            self.mark(node,2 if isinstance(node.ctx,ast.Store) else 1 if isinstance(node.ctx,ast.Load) else 0)

        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Name):
                self.mark(node.func,4)
    Visitor().visit(ast.parse(source))
    return out,frames


def features(source):
    # Python lexer supplies token and indentation boundaries. No syntax tree.
    lines=source.splitlines()
    seq=[]
    records=[]
    stack=[0]
    pending=None
    header=False
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        t,s,(line,col),_,_=tok
        if t==tokenize.INDENT:
            stack.append(pending if pending is not None else stack[-1])
            pending=None
            header=False
            continue
        if t==tokenize.DEDENT:
            stack.pop()
            continue
        if t in (tokenize.COMMENT,tokenize.NL): continue
        if pending is not None and not header:
            pending=None
        if s=='def':
            pending=line
            header=True
        if t==tokenize.NEWLINE:
            header=False
        if t==tokenize.NAME and not keyword.iskeyword(s):
            pos=(line,len(lines[line-1][:col].encode()))
            records.append((pos,s,pending if header else stack[-1],len(seq),int(header)))
            tag='NAME'
        elif t in (tokenize.NUMBER,tokenize.STRING): tag='LITERAL'
        elif t==tokenize.NEWLINE: tag='NL'
        else: tag=s if s in VOC else 'OTHER'
        seq.append(VOC.index(tag))
    x=np.zeros((len(records),6*WIDTH+1))
    for i,(_,_,_,j,flag) in enumerate(records):
        for k,d in enumerate((-3,-2,-1,1,2,3)):
            if 0<=j+d<len(seq): x[i,k*WIDTH+seq[j+d]]=1
        x[i,-1]=flag
    return records,x


def dataset(name):
    raw=(ROOT/(name+'.py')).read_bytes()
    src=raw.decode()
    rec,x=features(src)
    gold,frames=labels(src)
    y=np.array([gold.get(p,0) for p,*_ in rec])
    return rec,x,y,frames,hashlib.sha256(raw).hexdigest()


def edges(rec,roles,frames=None,flat=False):
    # Textual order proxy: defer simple writes until the next source line.
    seen={}
    pending=[]
    found={}
    prev=0
    for (pos,name,scope,_,_),role in zip(rec,roles):
        if prev!=pos[0]:
            seen.update(pending)
            pending=[]
            prev=pos[0]
        if frames is not None: scope=frames.get(pos,0)
        key=(0 if flat else scope,name)
        if role==3: seen[key]=pos
        if role==2: pending.append((key,pos))
        if role in (1,4) and key in seen: found[pos]=seen[key]
    return found


def train(seed):
    rng=np.random.default_rng(seed)
    x=np.concatenate([DATA[k][1] for k in TRAIN])
    y=np.concatenate([DATA[k][2] for k in TRAIN])
    p=[rng.normal(0,.12,(x.shape[1],48)),np.zeros(48),rng.normal(0,.12,(48,5)),np.zeros(5)]
    m=[0]*4
    u=[0]*4
    for _ in range(600):
        i=rng.integers(len(x),size=192)
        z=x[i]
        w,b,v,c=p
        h=np.tanh(z@w+b)
        l=h@v+c
        g=np.exp(l-l.max(1,keepdims=True))
        g/=g.sum(1,keepdims=True)
        g[np.arange(len(i)),y[i]]-=1
        g/=len(i)
        dh=(g@v.T)*(1-h*h)
        for j,d in enumerate([z.T@dh,dh.sum(0),h.T@g,g.sum(0)]):
            m[j]=.9*m[j]+.1*d
            u[j]=.999*u[j]+.001*d*d
            p[j]-=.003*m[j]/(np.sqrt(u[j])+1e-8)
    return p


def worker(seed):
    w,b,v,c=train(seed)
    stats={}
    for name in TEST:
        rec,x,y,frames,_=DATA[name]
        roles=(np.tanh(x@w+b)@v+c).argmax(1)
        gold=edges(rec,y,frames)
        row={'roles':[int((roles==y).sum()),len(y)],'confusion':np.bincount(5*y+roles,minlength=25).reshape(5,5).tolist()}
        for mode,pred in [('flat',edges(rec,roles,flat=True)),('scope',edges(rec,roles)),('gold_roles',edges(rec,y))]:
            row[mode]=[len(gold.items()&pred.items()),len(pred),len(gold)]
        stats[name]=row
    return stats


if __name__=='__main__':
    import multiprocessing as mp
    DATA={k:dataset(k) for k in TRAIN+TEST}
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs=list(pool.map(worker,range(9901,9909)))
    for mode in ('roles','scope','flat','gold_roles','confusion'):
        print(mode,np.sum([d[mode] for run in runs for d in run.values()],axis=0)/len(runs))
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(hashes={k:v[-1] for k,v in DATA.items()},runs=runs)))
