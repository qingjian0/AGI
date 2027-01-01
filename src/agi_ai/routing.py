"""Post-training three-expert calibration on separate files."""

import torch
from torch import nn


class Router(nn.Module):
    def __init__(self, dynamic=True):
        super().__init__()
        self.dynamic = dynamic
        self.linear = nn.Linear(12, 3)
        nn.init.zeros_(self.linear.weight)
        self.linear.bias.data.copy_(torch.tensor([6.0, 1.0, 1.0]).log())

    def features(self, p):
        top = p.topk(2).values
        confidence = top[:, :, 0]
        entropy = -(p * p.clamp_min(1e-12).log()).sum(-1) / 5.545
        overlap = (p * p.roll(1, 1)).sum(-1)
        x = torch.cat([confidence, confidence - top[:, :, 1], entropy, overlap], 1)
        return x if self.dynamic else torch.zeros_like(x)

    def forward(self, prior, local, generated):
        p = torch.stack([prior, local, generated], 1)
        weights = self.linear(self.features(p)).softmax(1)
        return (weights.unsqueeze(-1) * p).sum(1)

    def fit(self, prior, local, generated, y):
        p = torch.stack([prior, local, generated], 1).detach()
        x = self.features(p)
        target = p.gather(2, y[:, None, None].expand(-1, 3, 1)).squeeze(-1)
        opt = torch.optim.Adam(self.parameters(), lr=0.04)
        for _ in range(100):
            mass = (self.linear(x).softmax(1) * target).sum(1)
            loss = -mass.clamp_min(1e-12).log().mean() + 0.001 * self.linear.weight.square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return self
