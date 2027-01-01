"""Shared episodic reader. Context rows vote for observed values only."""

import torch
from torch import nn


class UnifiedModel(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(5, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, features, values, classes, fixed=False):
        # query similarity, age, source multiplicity, calibration, mutable flag
        logits = self.score(features).squeeze(-1)
        if fixed:
            logits = 8 * features[..., 0]
        weights = logits.softmax(-1)
        return weights.new_zeros((len(weights), classes)).scatter_add(1, values, weights)

    def transition(self, before, after, state):
        """Infer binary coordinate routing from paired states of one action.

        Assumes each output copies some input coordinate. No permutation supplied.
        """
        similarity = (after[:, :, None] == before[:, None, :]).float().mean(0)
        features = similarity.new_zeros((*similarity.shape, 5))
        features[..., 0] = similarity
        return self(features, state.expand(len(similarity), -1), 2)

    def calibrated_votes(self, features, votes):
        """Binary sources only. Requires fresh accuracy on separately resolved events."""
        corrected = features.clone()
        accuracy = features[:, :, 3]
        corrected[:, :, 3] = torch.maximum(accuracy, 1 - accuracy)
        return self(corrected, torch.where(accuracy < 0.5, 1 - votes, votes), 2)


class HybridModel(UnifiedModel):
    """Learn a distribution over all bytes and when to trust local memory."""

    def __init__(self, width=16):
        super().__init__(width)
        self.context = nn.Sequential(
            nn.Embedding(256, 12), nn.Flatten(), nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 257)
        )

    def components(self, features, values):
        local = super().forward(features, values, 256)
        raw = self.context(values[:, -8:])
        return local, raw[:, :256].softmax(-1), raw[:, 256:].sigmoid()

    def forward(self, features, values, classes, fixed=False):
        if fixed or classes != 256:
            return super().forward(features, values, classes, fixed)
        local, generated, gate = self.components(features, values)
        return torch.lerp(local, generated, gate)

    @staticmethod
    def fuse(prior, local, generated):
        """Combine frozen training memory with both current-context predictions."""
        return 0.75 * prior + 0.125 * (local + generated)


class SuffixMemory:
    """Immutable at inference. Fit on training windows only."""

    def __init__(self, windows):
        from collections import Counter, defaultdict

        self.counts = defaultdict(Counter)
        for window in windows:
            for length in range(9):
                self.counts[window[8 - length : 8]][window[8]] += 1

    def read(self, values):
        rows = []
        for tail in values[:, -8:].cpu().tolist():
            key = bytes(tail)
            p = [0.0] * 256
            for i in range(8, -1, -1):
                c = self.counts.get(key[i:])
                if not c:
                    break
                # One unit of backoff mass per distinct continuation.
                weight = len(c) if i < 8 else 0
                total = sum(c.values()) + weight
                p = [a * weight / total for a in p]
                for token, n in c.items():
                    p[token] += n / total
            rows.append(p)
        return torch.tensor(rows, device=values.device)
