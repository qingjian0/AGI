"""Python 3.12 stdlib, no imports of corpus modules. Run python source_transfer.py."""
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import sysconfig

ROOT = Path(sysconfig.get_path("stdlib"))
LEX = re.compile(rb'[a-zA-Z_]\w*|\d+|[^\s]')
TRAIN = "argparse ast calendar cmd codeop collections configparser contextlib csv dataclasses datetime decimal difflib dis enum filecmp fnmatch fractions functools glob graphlib heapq inspect ipaddress json/decoder logging os pathlib pickle pprint queue random re/_parser shlex shutil statistics string subprocess tarfile tempfile textwrap threading tokenize traceback types typing unittest/case urllib/parse uuid warnings weakref zipfile".split()
TEST = "base64 bisect bz2 colorsys copy email/utils gzip io linecache lzma mimetypes ntpath numbers optparse platform plistlib posixpath quopri reprlib selectors signal socket struct wave webbrowser zipapp".split()


def read(name):
    path = ROOT / (name + '.py')
    if not path.exists():
        path = ROOT / name / '__init__.py'
    return path.read_bytes()


def tasks(data):
    lines = data.splitlines()
    for func in ast.walk(ast.parse(data)):
        if not isinstance(func, ast.FunctionDef):
            continue
        names = {a.arg for a in func.args.args + func.args.posonlyargs}
        for stmt in func.body:
            if isinstance(stmt, ast.Return) and stmt.value:
                expr = ast.unparse(stmt.value).encode()
                if b'\n' in expr:
                    continue
                tree = ast.parse(expr, mode="eval")
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
                        continue
                    gold = node.id
                    if gold not in names or not gold.isascii():
                        continue
                    prefix = b'\n'.join(lines[func.lineno-1:stmt.lineno-1])
                    if not prefix or stmt.col_offset != func.col_offset + 4:
                        continue
                    left = prefix + b'\n    return ' + expr[:node.col_offset]
                    yield left, expr[node.end_col_offset:], sorted(n.encode() for n in names if n.isascii()), gold.encode()
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                names.update(n.id for n in ast.walk(stmt) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store))


def features(left, right, name):
    import numpy as np
    words = LEX.findall(left)
    ix = [i for i,v in enumerate(words) if v == name]
    count = len(ix)
    distance = len(words)-ix[-1] if ix else 999
    used = LEX.findall(left.rsplit(b'return ',1)[1]+b' '+right)
    base = [1/distance, np.log1p(distance)/6, np.log1p(count)/3,
            name in used, len(name)/12, name == b'self',
            any(words[i+1:i+2]==[b'='] for i in ix), name.isupper()]
    # Compare earlier contexts at three resolutions; all decisions copy an identifier.
    for size in (1,2,0):
        for a in (left,right[::-1]):
            target = name if a is left else name[::-1]
            if size:
                seq = a
                positions = [m.start() for m in re.finditer(re.escape(target),a)]
                step = size
            else:
                seq = LEX.findall(a)
                positions = [i for i,v in enumerate(seq) if v==target]
                step = 1
            base.extend([any(i>=k and seq[i-k:i]==seq[-k:] for i in positions)
                         for k in (step,2*step,3*step)])
    return base


def dataset(modules, seen):
    rows = []
    for mod in modules:
        for l,r,names,y in tasks(read(mod)):
            key = (l,r)
            if key in seen or len(names)<2:
                continue
            seen.add(key)
            rows.append((mod,[features(l,r,n) for n in names],names.index(y)))
    return rows


def worker(seed):
    import numpy as np
    result = {}
    for method, extra in [('basic',[]),('byte',list(range(8,14))),
                          ('pair',list(range(14,20))),('word',list(range(20,26))),
                          ('joint',list(range(8,26)))]:
        rng = np.random.default_rng(seed)
        cols = list(range(8))+extra
        x = X[:,cols]
        w = rng.normal(0,.25,(len(cols),24))
        v = rng.normal(0,.2,24)
        for i in range(600):
            ids = rng.integers(0,N,128)
            start = OFF[ids]
            end = OFF[ids+1]
            # Pairwise ranking, up to one random competing identifier per target.
            neg = start+rng.integers(1,end-start)
            neg = start+(neg-start+Y[ids])%(end-start)
            pos = start+Y[ids]
            batch = x[np.r_[pos,neg]]
            h = np.tanh(batch@w)
            diff = (h[:128]-h[128:])@v
            g = -1/(1+np.exp(diff))/128
            dh = np.r_[g,-g][:,None]*v*(1-h*h)
            w -= .15*batch.T@dh
            v -= .15*((h[:128]-h[128:]).T@g)
        scores = np.tanh(x@w)@v
        hits = Counter()
        for i in range(N,len(Y)):
            hits[ROWS[i][0]] += int(scores[OFF[i]:OFF[i+1]].argmax()==Y[i])
        result[method] = sum(hits.values())
        if method=='joint':
            result['modules'] = dict(hits)
            if seed==0:
                result['weights'] = [w.tolist(),v.tolist()]
    return result


if __name__=='__main__':
    import multiprocessing as mp
    import numpy as np
    seen = set()
    ROWS = dataset(TRAIN,seen)
    N = len(ROWS)
    ROWS += dataset(TEST,seen)
    X = np.vstack([row[1] for row in ROWS])
    OFF = np.cumsum([0]+[len(row[1]) for row in ROWS])
    Y = np.array([row[2] for row in ROWS])
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs = list(pool.map(worker,range(32)))
    print(json.dumps(dict(python=sys.version.split()[0],numpy=np.__version__,train=N,
        test=len(Y)-N,counts=Counter(r[0] for r in ROWS[N:]),
        nearest=sum(int(np.argmax(np.array(x)[:,0])==y) for _,x,y in ROWS[N:]),
        digest=hashlib.sha256(b''.join(map(read,TRAIN+TEST))).hexdigest(),runs=runs)))
