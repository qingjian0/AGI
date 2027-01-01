"""Learn an operation-conditioned composition table from composed labels."""

import numpy as np

from agi_ai.relation_transfer import pair_features, sigmoid

FIXED = np.array([[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 1.0]])


class CompositionLearner:
    def __init__(self, seed, width=16, fixed=False):
        rng = np.random.default_rng(seed)
        self.parameters = [
            rng.normal(0, 0.4, (8, width)),
            np.zeros(width),
            rng.normal(0, 0.2, (width, 1)),
            np.zeros(1),
            rng.normal(0, 0.3, (3, 4)),
        ]
        self.fixed = fixed
        self.reset_optimizer()

    def reset_optimizer(self):
        self.m = [np.zeros_like(x) for x in self.parameters]
        self.v = [np.zeros_like(x) for x in self.parameters]
        self.steps = 0

    def relation(self, pairs):
        x = pair_features(pairs)
        w, b, v, c, _ = self.parameters
        h = np.tanh(x @ w + b)
        p = sigmoid(h @ v + c)[..., 0]
        return p, h, x

    def composition(self, p, ops):
        u, v = p.T
        basis = np.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v), axis=1)
        table = FIXED if self.fixed else sigmoid(self.parameters[-1])
        t = table[ops]
        return (basis * t).sum(1), basis, t

    def predict(self, pairs, ops=None):
        p, _, _ = self.relation(pairs)
        return p[:, 0] if ops is None else self.composition(p, ops)[0]

    def step(self, pairs, y, ops=None, lr=0.02):
        p, h, x = self.relation(pairs)
        table_grad = np.zeros_like(self.parameters[-1])
        if ops is None:
            q = np.clip(p[:, 0], 1e-10, 1 - 1e-10)
            dp = ((q - y) / (q * (1 - q) * len(y)))[:, None]
        else:
            q, basis, t = self.composition(p, ops)
            q = np.clip(q, 1e-10, 1 - 1e-10)
            dq = (q - y) / (q * (1 - q) * len(y))
            u, v = p.T
            dp = dq[:, None] * np.stack(
                (
                    (1 - v) * (t[:, 2] - t[:, 0]) + v * (t[:, 3] - t[:, 1]),
                    (1 - u) * (t[:, 1] - t[:, 0]) + u * (t[:, 3] - t[:, 2]),
                ),
                1,
            )
            if not self.fixed:
                np.add.at(table_grad, ops, dq[:, None] * basis * t * (1 - t))
        dl = (dp * p * (1 - p))[..., None]
        _, b, v, _, _ = self.parameters
        dh = dl @ v.T * (1 - h * h)
        grads = [
            x.reshape(-1, 8).T @ dh.reshape(-1, len(b)),
            dh.sum((0, 1)),
            h.reshape(-1, len(b)).T @ dl.reshape(-1, 1),
            dl.sum((0, 1)),
            table_grad,
        ]
        self.steps += 1
        for i, (a, g) in enumerate(zip(self.parameters, grads, strict=True)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            a -= (
                lr
                * (self.m[i] / (1 - 0.9**self.steps))
                / (np.sqrt(self.v[i] / (1 - 0.999**self.steps)) + 1e-8)
            )
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
