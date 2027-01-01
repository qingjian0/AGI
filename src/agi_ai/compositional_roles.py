"""Factored event/argument role pointers for restricted lexical programs."""
import torch
from torch import nn

from agi_ai.role_generalization import PAD, LexicalBinding


class CompositionalRoles(LexicalBinding):
    """Shared role scores: event identity plus local argument identity.

    The four event and three argument classes are supplied; supervision still
    consists of the original nine offline role locations, not parse trees.
    """
    def __init__(self, width=24):
        super().__init__(width)
        self.roles = nn.Linear(2 * width, 7)
        self.register_buffer("event", torch.tensor([0, 0, 1, 1, 2, 2, 2, 3, 3]))
        self.register_buffer("argument", torch.tensor([0, 1, 0, 1, 0, 1, 2, 0, 1]))

    def forward(self, ids, equality, *, return_roles=False):
        e = self.embedding(ids)
        x, _ = self.context(e)
        raw = self.roles(x).transpose(1, 2)
        scores = (raw[:, self.event] + raw[:, 4 + self.argument]).masked_fill(
            ids[:, None] == PAD, -1e4)
        a = scores.softmax(-1)
        slots = a @ e
        keys, refs = a[:, [0, 2]], a[:, [4, 5, 7, 8]]
        affinity = refs @ equality @ keys.transpose(1, 2)
        reads = (16 * affinity).softmax(-1) @ slots[:, [1, 3]]
        gate = self.compare(torch.cat((reads[:, 0], reads[:, 1], slots[:, 6]), -1)).sigmoid()
        parity = self.parity(reads[:, 2:]).sigmoid().squeeze(-1)
        p = gate[:, 0] * parity[:, 0] + (1 - gate[:, 0]) * parity[:, 1]
        z = torch.logit(p.clamp(1e-5, 1 - 1e-5))
        return (z, scores) if return_roles else z
