"""Opt-in compact exact readout for the supplied-event learned frame router.

At READ, propagate the read gate backwards. Each write contributes its gate
times survival of subsequent writes to the queried variable. POP annihilates
survival in discarded frames. This avoids storing an F*N*L dense memory.
The event grammar, synchronized stack operations and declarations are supplied.
"""
import torch
from torch import nn
from torch.nn import functional as F

DECLARE, PUSH, POP, LOCAL, UP, READ = range(6)


class CompactFrameRouter(nn.Module):
    """Same nine trainable coefficients as the dense experimental router."""

    def __init__(self, declared=True):
        super().__init__()
        self.declared = declared
        self.score = nn.Parameter(torch.randn(3, 3) * .1)

    def forward(self, event, slots, names, frames, hard=False):
        batch = event.shape[0]
        declared = self.score.new_zeros(batch, frames, names)
        axis = torch.arange(frames, device=event.device)
        b = torch.arange(batch, device=event.device)
        active = 0
        history = []
        result = []
        lit = 0
        for step in range(event.shape[1]):
            op, var = event[:, step].unbind(1)
            kind = int(op[0])
            if kind == PUSH:
                assert bool((op == PUSH).all())
                active += 1
                continue
            if kind == POP:
                assert bool((op == POP).all())
                keep = (axis < active).to(declared.dtype)
                declared = declared * keep[None, :, None]
                history.append((None, keep, None))
                active -= 1
                continue
            if kind == DECLARE:
                assert bool((op == DECLARE).all())
                gate = (axis == active).to(declared.dtype).expand(batch, -1)
                name_mask = F.one_hot(var, names).to(declared.dtype)
                declared = torch.maximum(declared, gate[:, :, None] * name_mask[:, None, :])
            else:
                d = active - axis
                age = d.clamp_min(0) / (d.clamp_min(0) + 1.)
                present = declared[b, :, var]
                if self.declared == "density":
                    present = declared.mean(-1)
                elif not self.declared:
                    present = present * 0
                features = torch.stack([age.expand(batch, -1),
                                        (axis == active).expand(batch, -1).to(declared.dtype),
                                        present], -1)
                index = torch.where(op == LOCAL, 0, torch.where(op == UP, 1, 2))
                logits = (features * self.score[index, None]).sum(-1)
                logits = logits.masked_fill(axis > active, -1e9)
                gate = logits.softmax(-1)
                if hard:
                    gate = F.one_hot(gate.argmax(-1), frames).to(declared.dtype)
            if kind == READ:
                survival = gate
                contributions = []
                for written_var, write_gate, _ in reversed(history):
                    if written_var is None:
                        survival = survival * write_gate[None, :]
                    else:
                        same = (written_var == var).to(gate.dtype)[:, None]
                        relevant = write_gate * same
                        contributions.append((survival * relevant).sum(-1))
                        survival = survival * (1 - relevant)
                # Future literal slots are structurally zero, never inspected.
                weights = (torch.stack(contributions[::-1], dim=-1) if contributions
                           else gate.new_zeros(batch, 0))
                result.append(F.pad(weights, (0, slots - lit)))
                continue
            history.append((var, gate, lit))
            lit += 1
        return torch.stack(result, 1)
