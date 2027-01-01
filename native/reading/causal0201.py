"""Interventional identification under observational equivalence.
Three binary SCMs from lesson 228. Each query uses a fresh unit.
"""
import csv
import numpy as np

# P(response=1 | do(A=0) or do(B=0), hypothesis).
# H0: B=A xor E. H1: A=B xor E. H2: A=C, B=C xor E.
# Root bits are uniform; E=1 with probability 1-q.
def likelihood(q):
    return np.array([[1-q, .5, .5], [.5, 1-q, .5]])

def entropy(p):
    return -(p * np.log2(np.maximum(p, 1e-300))).sum(axis=-1)

def main():
    rng = np.random.default_rng(201228)
    rows = []
    n = 12000
    for q in [.55, .7, .9]:
        truth = rng.integers(0, 3, n)
        # Shared potential outcomes for paired policies, fresh unit each step.
        u = rng.random((n, 32, 2))
        actual = likelihood(q)
        for assumed in sorted(set([q, .9])):
            model = likelihood(assumed)
            for policy in ['only_A', 'only_B', 'alternate', 'information']:
                p = np.full((n, 3), 1/3)
                for t in range(32):
                    if policy == 'only_A':
                        action = np.zeros(n, dtype=int)
                    elif policy == 'only_B':
                        action = np.ones(n, dtype=int)
                    elif policy == 'alternate':
                        action = np.full(n, t % 2)
                    else:
                        # Expected entropy reduction under current posterior.
                        gains = []
                        for l in model:
                            prob = p @ l
                            yes = p*l / prob[:, None]
                            no = p*(1-l) / (1-prob[:, None])
                            gains.append(entropy(p)-prob*entropy(yes)-(1-prob)*entropy(no))
                        action = np.argmax(np.stack(gains, axis=1), axis=1)
                    y = u[np.arange(n), t, action] < actual[action, truth]
                    l = model[action]
                    p *= np.where(y[:, None], l, 1-l)
                    p /= p.sum(axis=1, keepdims=True)
                    if t+1 in [4, 8, 16, 32]:
                        pred = p.argmax(axis=1)
                        target = np.eye(3)[truth]
                        rows.append(dict(q=q, assumed=assumed, policy=policy,
                                         budget=t+1, accuracy=float((pred==truth).mean()),
                                         brier=float(((p-target)**2).sum(axis=1).mean()),
                                         mean_confidence=float(p.max(axis=1).mean())))
    with open('causal0201.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    for r in rows:
        if r['q']==.7 and r['budget']==16:
            print(r)

if __name__ == '__main__':
    main()
