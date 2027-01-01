"""Learn a shared symmetric pair relation and compose it across disjoint domains."""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def pair_features(pairs):
    return np.abs(pairs[..., 0, :] - pairs[..., 1, :])


class RelationLearner:
    """Shared learned relation with a fixed differentiable XOR compositor."""

    def __init__(self, seed, width=16):
        rng = np.random.default_rng(seed)
        self.parameters = [
            rng.normal(0, 0.4, (8, width)),
            np.zeros(width),
            rng.normal(0, 0.2, (width, 1)),
            np.zeros(1),
        ]
        self.reset_optimizer()

    def reset_optimizer(self):
        self.m = [np.zeros_like(p) for p in self.parameters]
        self.v = [np.zeros_like(p) for p in self.parameters]
        self.steps = 0

    def relation(self, pairs):
        x = pair_features(pairs)
        w, b, v, c = self.parameters
        h = np.tanh(x @ w + b)
        p = sigmoid(h @ v + c)[..., 0]
        return p, h, x

    def predict(self, pairs, target=False):
        p, _, _ = self.relation(pairs)
        return p[:, 0] + p[:, 1] - 2 * p[:, 0] * p[:, 1] if target else p[:, 0]

    def step(self, pairs, y, target=False, lr=0.01):
        p, h, x = self.relation(pairs)
        q = p[:, 0] + p[:, 1] - 2 * p[:, 0] * p[:, 1] if target else p[:, 0]
        q = np.clip(q, 1e-10, 1 - 1e-10)
        dq = (q - y) / (q * (1 - q) * len(y))
        dp = dq[:, None] * (1 - 2 * p[:, ::-1]) if target else dq[:, None]
        dl = (dp * p * (1 - p))[..., None]
        _w, b, v, _c = self.parameters
        dh = dl @ v.T * (1 - h * h)
        grads = [
            x.reshape(-1, 8).T @ dh.reshape(-1, len(b)),
            dh.sum((0, 1)),
            h.reshape(-1, len(b)).T @ dl.reshape(-1, 1),
            dl.sum((0, 1)),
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
