"""Paired synthetic linear transfer with equal new-label budgets."""
import csv
import numpy as np

def fit(x, y, prior, strength):
    d = x.shape[1]
    return np.linalg.solve(x.T @ x + strength*np.eye(d),
                           x.T @ y + strength*prior)

def main():
    rng = np.random.default_rng(401500)
    rows = []
    d, trials = 6, 400
    zero = np.zeros(d)
    for shift in ('same', 'partial', 'reversed'):
        for budget in (8, 16, 32):
            losses = {k: [] for k in ('scratch_all', 'transfer_all',
                                       'select_split', 'scratch_split')}
            for _ in range(trials):
                old = rng.normal(size=d)
                target = old.copy()
                if shift == 'partial':
                    target[:3] *= -1
                elif shift == 'reversed':
                    target *= -1
                xo = rng.normal(size=(64, d))
                yo = xo @ old + rng.normal(scale=.5, size=64)
                prior = fit(xo, yo, zero, 1.)
                x = rng.normal(size=(budget, d))
                y = x @ target + rng.normal(scale=.5, size=budget)
                xt = rng.normal(size=(256, d))
                yt = xt @ target
                split = budget - max(2, budget//4)
                candidates = [fit(x[:split], y[:split], prior, lam)
                              for lam in (.01, 1., 10., 100.)]
                best = min(candidates, key=lambda w: np.mean((x[split:] @ w-y[split:])**2))
                models = [fit(x, y, zero, 1.), fit(x, y, prior, 10.),
                          best, fit(x[:split], y[:split], zero, 1.)]
                for name, w in zip(losses, models):
                    losses[name].append(np.mean((xt @ w-yt)**2))
            for name, vals in losses.items():
                rows.append(dict(shift=shift, budget=budget, method=name,
                                 mean_mse=np.mean(vals), se=np.std(vals, ddof=1)/np.sqrt(trials)))
    with open('results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

if __name__ == '__main__':
    main()
