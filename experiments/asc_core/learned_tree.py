"""ASC: fit one new binary operation and infer its grouping with known clauses.
Run OPENBLAS_NUM_THREADS=1 python learned_tree.py > learned-tree.json
Costs: 8 single-operation examples and up to 8 composition checks per task.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import random
import numpy as np
from core import TEST, train
from compose import rank, reference

TREES = (((0, 1), 2), 3), ((0, (1, 2)), 3), ((0, 1), (2, 3)), (0, ((1, 2), 3)), (0, (1, (2, 3)))


def fit(samples):
    """Only integer bilinear-affine functions. Reject inconsistent or ambiguous support."""
    x = np.array([[1, a, b, a*b] for a, b, _ in samples])
    y = np.array([z for _, _, z in samples])
    w, _, dim, _ = np.linalg.lstsq(x, y, rcond=None)
    rounded = np.rint(w).astype(int)
    if dim == 4 and np.array_equal(x @ rounded, y):
        return tuple(map(int, rounded))
    return None


def program(tree, ops, w):
    # Inorder node positions identify the three operators in the prompt.
    def build(node):
        if isinstance(node, int):
            return f'x[{node}]', node
        a, last = build(node[0])
        b, end = build(node[1])
        k = ops[last]
        expr = [f'({a}+{b})', f'({a}-{b})', f'({a}*{b})',
                f'max({a},{b})', f'min({a},{b})', f'new({a},{b})'][k]
        return expr, end

    code = 'def new(a,b): return %d+(%d)*a+(%d)*b+(%d)*a*b\n' % w
    code += 'def solve(x): return ' + build(tree)[0]
    scope = {'__builtins__': {'max': max, 'min': min}}
    exec(code, scope)
    return scope['solve']


def oracle(node, ops, w, x):
    if isinstance(node, int):
        return x[node], node
    a, pos = oracle(node[0], ops, w, x)
    b, end = oracle(node[1], ops, w, x)
    k = ops[pos]
    c,u,v,t = w
    return (reference((k,), (a,b)) if k < 5 else c+u*a+v*b+t*a*b), end


def worker(seed):
    rng = random.Random(43000+seed)
    model = train(seed)
    out = {}
    for _ in range(256):
        w = (rng.choice([-3,-2,2,3]), *(rng.choice([-2,-1,1,2]) for _ in range(3)))
        c,u,v,t = w
        samples = [(a,b,c+u*a+v*b+t*a*b) for a,b in
                   rng.sample([(i,j) for i in range(-3,4) for j in range(-3,4)],8)]
        learned = fit(samples)
        target = [rng.randrange(5),rng.randrange(5)]
        idx = rng.randrange(3)
        tokens = [TEST[k] for k in target]
        tokens.insert(idx,'新算子')
        target.insert(idx,5)
        shape = rng.choice(TREES)
        def point(lo,hi):
            x = tuple(rng.choice([-1,1])*rng.randint(lo,hi) for _ in range(4))
            return x, oracle(shape,target,w,x)[0]
        visible = [point(0,5) for _ in range(8)]
        hidden = [point(16,50) for _ in range(32)]
        prompt = '；'.join(k for k in tokens if k != '新算子')
        candidates = rank(model,prompt,6,{})
        for mode, seqs, trees, budget in [
            ('left', candidates, TREES[:1],8),
            ('random',rng.sample([(i//5,i%5) for i in range(25)],6),TREES,8),
            ('neural1',candidates,TREES,1),
            ('neural8',candidates,TREES,8),
            ('all',rank(model,prompt,25,{}),TREES,8)]:
            row = out.setdefault(mode,[0,0,0,0,0])
            row[0]+=1
            if learned is None:
                continue
            found = False
            for pair in seqs:
                ops = list(pair)
                ops.insert(tokens.index('新算子'),5)
                for tree in trees:
                    row[4]+=1
                    f = program(tree,ops,learned)
                    if all(f(x)==y for x,y in visible[:budget]):
                        row[1]+=1
                        row[2]+=int(all(f(x)==y for x,y in hidden))
                        row[3]+=int(tree==shape and ops==target)
                        found=True
                        break
                if found:
                    break
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(8) as pool:
        runs = list(pool.map(worker,range(32)))
    totals = {k:np.sum([r[k] for r in runs],axis=0).tolist() for k in runs[0]}
    print(json.dumps(dict(seeds=list(range(32)),fields=['tasks','accepted','held32','exact','compiled'],
                          totals=totals,runs=runs)))
