"""Finite parity hypotheses under restricted and active observations."""
import csv
import itertools
import numpy as np

def main():
    rng = np.random.default_rng(311330)
    inputs = np.arange(256)
    def signs(code):
        return np.array([1 - 2*((int(x)&code).bit_count()%2) for x in inputs])
    restricted = inputs[(inputs & 1) == ((inputs >> 1) & 1)]
    rows = []
    n = 400
    for order in [3, 4]:
        truth_codes = [sum(1 << j for j in s) for s in itertools.combinations(range(8), order)]
        true_ids = rng.integers(len(truth_codes), size=n)
        truth = np.stack([signs(truth_codes[i]) for i in true_ids])
        for noise in [0., .15]:
            flips = rng.random((n, 32)) < noise
            random_inputs = rng.integers(256, size=(n, 32))
            restricted_inputs = rng.choice(restricted, size=(n, 32))
            jitter = rng.random((n, 32, 256)) * 1e-10
            for max_order in [3, 4]:
                codes = [sum(1 << j for j in s) for k in range(max_order+1)
                         for s in itertools.combinations(range(8), k)]
                h = np.stack([signs(c) for c in codes], axis=1).astype(float)
                for policy in ['restricted_random', 'uniform_random', 'active']:
                    weights = np.full((n, len(codes)), 1/len(codes))
                    alive = np.ones(n, dtype=bool)
                    for t in range(32):
                        if policy == 'active':
                            mean = weights @ h.T
                            query = np.argmin(np.abs(mean) + jitter[:, t], axis=1)
                        elif policy == 'uniform_random':
                            query = random_inputs[:, t]
                        else:
                            query = restricted_inputs[:, t]
                        y = truth[np.arange(n), query] * np.where(flips[:, t], -1, 1)
                        match = h[query] == y[:, None]
                        weights *= np.where(match, 1-noise, noise)
                        total = weights.sum(axis=1, keepdims=True)
                        alive &= total[:, 0] > 0
                        weights = np.divide(weights, total, out=np.full_like(weights, 1/len(codes)), where=total>0)
                        if t+1 in [4, 8, 16, 32]:
                            pred = np.where(weights @ h.T >= 0, 1, -1)
                            scores = (pred == truth).mean(axis=1)
                            # A contradicted model abstains. Random-guess equivalent
                            # is reported separately from coverage.
                            scores[~alive] = .5
                            ids = weights.argmax(axis=1)
                            exact = alive & (np.array(codes)[ids] == np.array(truth_codes)[true_ids])
                            rows.append(dict(order=order, max_order=max_order, noise=noise,
                                policy=policy, budget=t+1, coverage=alive.mean(),
                                uniform_test_accuracy=scores.mean(), exact_rule=exact.mean(),
                                mean_max_posterior=weights.max(axis=1)[alive].mean() if alive.any() else 0.))
    with open('results.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    for r in rows:
        if r['noise']==.15 and r['budget']==16 and r['policy']=='active': print(r)

if __name__ == '__main__':
    main()
