"""Learn soft latent segmentation from ordered raw binary records."""

import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def design(t):
    """All possible suffixes, plus preceding prefix means; no true boundary."""
    i = np.arange(t)
    mask = i[None, :] >= i[:, None]
    suffix = mask / (t - i)[:, None]
    prefix = (~mask) / np.maximum(i, 1)[:, None]
    return suffix, prefix


class SegmentModel:
    def __init__(self, seed, width=128):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.15, (9, width))
        self.b = np.zeros(width)
        self.head = rng.normal(0, 0.1, width)
        self.gate = rng.normal(0, 0.1, (2, width))
        self.bias = np.zeros(1)
        self.prior = np.zeros(12)

    @property
    def params(self):
        return [self.w, self.b, self.head, self.gate, self.bias, self.prior]

    def forward(self, records, query):
        t = records.shape[1]
        if t != len(self.prior):
            raise ValueError("expected 12 records")
        x = np.concatenate([records, np.broadcast_to(query[:, None], (*records.shape[:2], 4))], -1)
        h = np.tanh(x @ self.w + self.b)
        s, p = design(t)
        last = s @ h
        first = p @ h
        experts = sigmoid(last @ self.head + self.bias)
        gate = softmax(last @ self.gate[0] + first @ self.gate[1] + self.prior)
        return (experts * gate).sum(1), gate, (x, h, s, p, last, first, experts)

    def predict(self, records, query):
        pred, gate, _ = self.forward(records, query)
        return pred, gate

    def gradients(self, records, query, labels):
        pred, gate, (x, h, s, p, last, first, experts) = self.forward(records, query)
        dp = (pred - labels) / np.maximum(pred * (1 - pred), 1e-8) / len(labels)
        de = dp[:, None] * gate * experts * (1 - experts)
        dg = dp[:, None] * gate * (experts - pred[:, None])
        dlast = de[..., None] * self.head + dg[..., None] * self.gate[0]
        dfirst = dg[..., None] * self.gate[1]
        dh = (s.T @ dlast + p.T @ dfirst) * (1 - h * h)
        return [
            x.reshape(-1, 9).T @ dh.reshape(-1, h.shape[-1]),
            dh.sum((0, 1)),
            (de[..., None] * last).sum((0, 1)),
            np.stack([(dg[..., None] * last).sum((0, 1)), (dg[..., None] * first).sum((0, 1))]),
            np.array([de.sum()]),
            dg.sum(0),
        ]


class FlatModel:
    def __init__(self, seed, width=26):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.12, (64, width))
        self.b = np.zeros(width)
        self.head = rng.normal(0, 0.1, width)
        self.bias = np.zeros(1)

    @property
    def params(self):
        return [self.w, self.b, self.head, self.bias]

    def forward(self, records, query):
        x = np.concatenate([records.reshape(len(records), -1), query], -1)
        h = np.tanh(x @ self.w + self.b)
        return sigmoid(h @ self.head + self.bias), x, h

    def predict(self, records, query):
        return self.forward(records, query)[0], None

    def gradients(self, records, query, labels):
        pred, x, h = self.forward(records, query)
        dz = (pred - labels) / len(labels)
        dh = dz[:, None] * self.head * (1 - h * h)
        return [x.T @ dh, dh.sum(0), h.T @ dz, np.array([dz.sum()])]


class Adam:
    def __init__(self, params):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads, lr=0.003):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v, strict=True):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            p -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)
