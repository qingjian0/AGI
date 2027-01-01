"""Episode-conditioned differentiable retrieval over raw byte-key/value records."""

import numpy as np


def softmax(x, axis=-1):
    z = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


class AdaptiveMemory:
    """Learn two slot-attention heads conditioned by demonstration likelihood.

    Exact byte identity is an addressing prior; slot scores are learned.
    """

    def __init__(self, slots=12, seed=0):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, 0.15, (2, slots))
        self.log_beta = 0.0

    def forward(self, records, queries, labels, support):
        match = records[:, None, :, 0] == queries[:, :, None]
        if not match.any(axis=-1).all():
            raise ValueError("missing raw-byte address")
        logits = np.where(match[:, :, None, :], self.weights[None, None], -1e9)
        p = softmax(logits)
        support_hit = records[:, None, :, 1] == labels[:, :, None]
        prob = np.einsum("bqhl,bql->bqh", p, support_hit).clip(1e-12)
        stats = np.log(prob[:, :support]).sum(axis=1)
        beta = np.exp(self.log_beta)
        gate = softmax(stats * beta)
        mixture = np.einsum("bh,bhl->bl", gate, p[:, -1])
        return p, prob, stats, beta, gate, mixture

    def predict(self, records, queries, demonstrations):
        support = demonstrations.shape[1]
        labels = np.concatenate([demonstrations, np.zeros((len(records), 1), int)], axis=1)
        *_, mixture = self.forward(records, queries, labels, support)
        return records[np.arange(len(records)), mixture.argmax(1), 1]

    def train_step(self, records, queries, labels, support, lr=0.1):
        p, prob, stats, beta, gate, _ = self.forward(records, queries, labels, support)
        posterior = softmax(np.log(gate.clip(1e-12)) + np.log(prob[:, -1]))
        dg = gate - posterior
        coeff = np.concatenate(
            [np.repeat((dg * beta)[:, None], support, axis=1), -posterior[:, None]],
            axis=1,
        )
        hit = records[:, None, :, 1] == labels[:, :, None]
        grad = p * (hit[:, :, None] / prob[..., None] - 1.0)
        self.weights -= lr * (grad * coeff[..., None]).sum((0, 1)) / len(records)
        self.log_beta = float(
            np.clip(self.log_beta - lr * (dg * stats * beta).sum(1).mean(), -3, 3)
        )
        return float(-np.log((gate * prob[:, -1]).sum(1)).mean())
