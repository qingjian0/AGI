"""Small trainable episode-conditioned binary transition model (CPU NumPy)."""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


class TransitionLearner:
    """Shared record encoder and two chronological pools, or flat MLP control."""

    def __init__(self, seed, relational):
        rng = np.random.default_rng(seed)
        self.relational = relational
        shapes = [(9, 40), (84, 16), (16, 1)] if relational else [(54, 32), (32, 1)]
        self.weights = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in shapes]
        self.biases = [np.zeros(b) for _, b in shapes]
        self.params = sum(x.size for x in self.weights + self.biases)
        self.m = [np.zeros_like(x) for x in self.weights + self.biases]
        self.v = [np.zeros_like(x) for x in self.weights + self.biases]
        self.steps = 0

    def forward(self, records, query):
        w, b = self.weights, self.biases
        if self.relational:
            x = np.concatenate(
                [records, np.broadcast_to(query[:, None], (*records.shape[:2], 4))], 2
            )
            h = np.tanh(x @ w[0] + b[0])
            z = np.concatenate([h[:, :4].mean(1), h[:, 4:].mean(1), query], 1)
            a = np.tanh(z @ w[1] + b[1])
            p = sigmoid(a @ w[2] + b[2])[:, 0]
            return p, (x, h, z, a)
        z = np.concatenate([records.reshape(len(records), -1), query], 1)
        a = np.tanh(z @ w[0] + b[0])
        return sigmoid(a @ w[1] + b[1])[:, 0], (z, a)

    def predict(self, records, query):
        return self.forward(records, query)[0]

    def step(self, records, query, y, lr=0.003):
        p, cache = self.forward(records, query)
        d = (p - y)[:, None] / len(y)
        w = self.weights
        if self.relational:
            x, h, z, a = cache
            da = (d @ w[2].T) * (1 - a * a)
            dz = da @ w[1].T
            dh = np.concatenate(
                [np.repeat(dz[:, None, :40] / 4, 4, 1), np.repeat(dz[:, None, 40:80] / 6, 6, 1)], 1
            ) * (1 - h * h)
            gw = [x.reshape(-1, 9).T @ dh.reshape(-1, 40), z.T @ da, a.T @ d]
            gb = [dh.sum((0, 1)), da.sum(0), d.sum(0)]
        else:
            z, a = cache
            da = (d @ w[1].T) * (1 - a * a)
            gw = [z.T @ da, a.T @ d]
            gb = [da.sum(0), d.sum(0)]
        self.steps += 1
        for i, (param, grad) in enumerate(zip(self.weights + self.biases, gw + gb, strict=True)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * grad
            self.v[i] = 0.999 * self.v[i] + 0.001 * grad**2
            param -= (
                lr
                * (self.m[i] / (1 - 0.9**self.steps))
                / (np.sqrt(self.v[i] / (1 - 0.999**self.steps)) + 1e-8)
            )
        return -np.mean(y * np.log(p.clip(1e-10)) + (1 - y) * np.log((1 - p).clip(1e-10)))
