import itertools
import json
import numpy as np

FULL = 65535
names = ['a', '~a', 'b', '~b', 'c', '~c', 'd', '~d']
masks = []
for j in range(4):
    m = sum(((x >> j) & 1) << x for x in range(16))
    masks.extend([m, FULL ^ m])
ops = [lambda a,b: a & b, lambda a,b: a | b, lambda a,b: a ^ b]
symbols = ['&', '|', '^']

def make_data():
    programs = {}
    for a, p, b, q, c in itertools.product(range(8), range(3), range(8), range(3), range(8)):
        m = ops[q](ops[p](masks[a], masks[b]), masks[c])
        programs.setdefault(m, (a,p,b,q,c))
    # Exclude functions expressible with zero or one operation.
    simple = set(masks) | {op(a,b) for op in ops for a in masks for b in masks}
    return [(m, prog) for m, prog in sorted(programs.items()) if m not in simple]

def evaluate_program(t):
    a,p,b,q,c = map(int, t)
    return ops[q](ops[p](masks[a], masks[b]), masks[c])

def run(seed, data):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    cut = int(.8 * len(data))
    train = [data[i] for i in order[:cut]]
    test = [data[i] for i in order[cut:]]
    def inputs(rows):
        return np.array([[2*((m >> x)&1)-1 for x in range(16)] for m,_ in rows], dtype=float)
    X, Xt = inputs(train), inputs(test)
    Y = np.array([p for _,p in train])
    sizes = [8,3,8,3,8]
    W = rng.normal(0, .15, (16,128))
    b = np.zeros(128)
    V = [rng.normal(0, .12, (128,s)) for s in sizes]
    d = [np.zeros(s) for s in sizes]
    params = [W,b,*V,*d]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    for step in range(1, 1601):
        h = np.tanh(X @ W + b)
        dh = np.zeros_like(h)
        gv, gd = [], []
        for j in range(5):
            z = h @ V[j] + d[j]
            z -= z.max(axis=1, keepdims=True)
            prob = np.exp(z)
            prob /= prob.sum(axis=1, keepdims=True)
            prob[np.arange(len(X)), Y[:,j]] -= 1
            prob /= len(X)
            gv.append(h.T @ prob)
            gd.append(prob.sum(axis=0))
            dh += prob @ V[j].T
        dz = dh * (1-h*h)
        grads = [X.T @ dz, dz.sum(axis=0), *gv, *gd]
        for i, (p,g) in enumerate(zip(params, grads)):
            first[i] *= .9
            first[i] += .1*g
            second[i] *= .999
            second[i] += .001*g*g
            p -= .003 * (first[i]/(1-.9**step)) / (np.sqrt(second[i]/(1-.999**step))+1e-8)
    def metrics(rows, x):
        h = np.tanh(x @ W + b)
        tokens = np.stack([(h @ V[j] + d[j]).argmax(axis=1) for j in range(5)], axis=1)
        pred = [evaluate_program(t) for t in tokens]
        truth = [m for m,_ in rows]
        exact = sum(a==b for a,b in zip(pred,truth))/len(rows)
        bit = sum(16-(a^b).bit_count() for a,b in zip(pred,truth))/(16*len(rows))
        return dict(exact=exact, truth_table_accuracy=bit)
    return dict(seed=seed, train=metrics(train,X), heldout=metrics(test,Xt))

if __name__ == '__main__':
    data = make_data()
    assert all(evaluate_program(p)==m for m,p in data)
    results = [run(seed,data) for seed in range(5)]
    report = dict(functions=len(data), steps=1600, results=results)
    with open('native_cognition_122_results.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
