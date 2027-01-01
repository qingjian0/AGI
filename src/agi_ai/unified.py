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
