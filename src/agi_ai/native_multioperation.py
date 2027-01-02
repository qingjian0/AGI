"""Learn a shared decimal state transition with operation-conditioned coordinates.

The restricted parser provides decimal bytes, operand order and glyph. The
cell may learn two distinct operations as conjugate coordinate maps into one
transition table. The anchored version initializes the known complement/identity
coordinate maps and carry/sign orientation, but learns every parameter and
receives no intermediate carry labels. It is not raw-source semantic parsing.
"""
import keyword
import re

import torch
from torch import nn
from torch.nn import functional as F

from .causal_computation import digit_tensor

_ASSIGN = re.compile(rb"[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*=[ \t]*(0|[1-9][0-9]*)[ \t]*")
_QUERY = re.compile(rb"[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*([+-])[ \t]*"
                    rb"([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*=>[ \t]*")


def parse(prompt):
    if type(prompt) is not bytes:
        raise ValueError("expected bytes")
    lines = prompt.split(b"\n")
    if not 2 <= len(lines) <= 257:
        raise ValueError("unsupported assignment count")
    vals = {}
    for line in lines[:-1]:
        m = _ASSIGN.fullmatch(line)
        if m is None:
            raise ValueError("invalid assignment")
        k, v = m.groups()
        if len(v) > 64 or keyword.iskeyword(k.decode("ascii")) or k == b"__debug__":
            raise ValueError("invalid assignment")
        vals[k] = v
    m = _QUERY.fullmatch(lines[-1])
    if m is None:
        raise ValueError("invalid expression")
    a, glyph, b = m.groups()
    if a not in vals or b not in vals:
        raise ValueError("unbound key")
    return (vals[a], vals[b]), int(glyph == b"-")


class SharedDecimalCell(nn.Module):
    """One kernel, two learned coordinates, two-state belief.

    Input op is the parsed glyph, not a discovered operation. For both
    operations use both operand directions. The sign readout decides whether
    to emit the original or reverse magnitude, and the overflow readout is
    learned separately. No hard-coded carry in the transition kernel.
    """
    def __init__(self, recurrent=True, anchored=False):
        super().__init__()
        self.recurrent = recurrent
        self.kernel = nn.Parameter(torch.randn(10, 10, 2, 20) * .1)
        self.coordinates = nn.Parameter(torch.randn(2, 10, 10) * .1)
        self.initial = nn.Parameter(torch.randn(2, 2) * .1)
        self.sign = nn.Parameter(torch.randn(2, 2, 2) * .1)
        self.leading = nn.Parameter(torch.randn(2, 2, 2) * .1)
        if anchored:
            with torch.no_grad():
                # Known 9's-complement coordinate changes, not arithmetic outputs.
                self.coordinates.fill_(-3.)
                self.coordinates[0].diagonal().fill_(3.)
                self.coordinates[1].copy_(self.coordinates[0].flip(-1))
                self.initial.copy_(torch.tensor([[3., -3.], [-3., 3.]]))
                self.sign.copy_(torch.tensor([[[1., -1.], [1., -1.]],
                                              [[-1., 1.], [1., -1.]]]))
                self.leading.copy_(torch.tensor([[[1., -1.], [-1., 1.]],
                                                 [[1., -1.], [1., -1.]]]))

    def forward(self, digits, ops):
        # [B,2,W], op ID from raw glyph. Return both operand directions.
        if digits.ndim != 3 or digits.shape[1] != 2 or digits.shape[2] < 1:
            raise ValueError("invalid digits")
        digits = torch.cat([digits, digits.flip(1)], dim=0)
        ops = torch.cat([ops, ops], dim=0)
        k = self.kernel.softmax(-1).reshape(10, 10, 2, 10, 2)
        map_ = self.coordinates.softmax(-1)
        start = self.initial.softmax(-1)[ops]
        belief = start
        outputs = []
        for i in range(digits.shape[-1]):
            if not self.recurrent:
                belief = start
            # Marginalize latent right-digit coordinate then prior state.
            weights = map_[ops, digits[:, 1, i]]
            table = k[digits[:, 0, i]]
            joint = (weights[:, :, None, None, None] * table
                     * belief[:, None, :, None, None]).sum((1, 2))
            outputs.append(joint.sum(-1))
            belief = joint.sum(1)
        sign = torch.bmm(belief[:, None], self.sign.softmax(-1)[ops])[:, 0]
        lead = torch.bmm(belief[:, None], self.leading.softmax(-1)[ops])[:, 0]
        return torch.stack(outputs, dim=1), sign, lead

    def objective(self, digits, ops, target_digits, sign, lead):
        probs, signs, leading = self(digits, ops)
        return (F.nll_loss(probs.clamp_min(1e-9).log().flatten(0, 1), target_digits.flatten())
                + F.nll_loss(signs.clamp_min(1e-9).log(), sign)
                + F.nll_loss(leading.clamp_min(1e-9).log(), lead))

    @torch.no_grad()
    def generate(self, prompts, limit=80):
        if type(limit) is not int or limit < 1:
            raise ValueError("invalid output cap")
        groups = {}
        rows = [b""] * len(prompts)
        for i, p in enumerate(prompts):
            try:
                pair, op = parse(p)
            except ValueError:
                continue
            groups.setdefault(max(map(len, pair)), []).append((i, pair, op))
        for width, group in groups.items():
            device = self.kernel.device
            digits = digit_tensor([pair for _, pair, _ in group], width=width).to(device)
            ops = torch.tensor([op for _, _, op in group], device=device)
            vals, signs, leads = self(digits, ops)
            vals = vals.argmax(-1).tolist()
            sign = signs[:len(group)].argmax(-1).tolist()
            lead = leads.argmax(-1).tolist()
            for j, (i, _, _) in enumerate(group):
                index = j + len(group) * sign[j]
                magnitude = bytes([48 + lead[index]] + [48+d for d in vals[index][::-1]])
                # Strip leading zeros; format sign, with no arithmetic evaluation.
                magnitude = magnitude.lstrip(b'0') or b'0'
                rows[i] = ((b'-' if sign[j] else b'')+magnitude+b'\n')[:limit]
        return rows
