"""Restricted decimal product composition from a learned local digit table.

Positional multiplication and digit boundaries are supplied as an inductive
bias. A learned digit product emits two decimal symbols; a separately learned
addition kernel combines shifted contributions. No multiplication of operand
values happens at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F


class DigitProduct(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.randn(10, 10, 2, 10) * .1)

    def forward(self, pairs):
        return self.table[pairs[..., 0], pairs[..., 1]]

    def objective(self, pairs, target):
        return F.cross_entropy(self(pairs).reshape(-1, 10), target.reshape(-1))


class HardFrozenAddition:
    """Deterministic argmax realization of the frozen learned addition chart.

    Inputs and outputs are little-endian fixed-width decimal digit tensors.
    Values must fit the supplied width (modulo that width otherwise).
    """
    def __init__(self, learned, recurrent=True):
        self.table = learned.kernel.detach().argmax(-1)
        self.right = learned.coordinates[0].detach().argmax(-1)
        self.initial = int(learned.initial[0].detach().argmax())
        self.recurrent = recurrent

    def __call__(self, a, b):
        if a.shape != b.shape or a.ndim < 1:
            raise ValueError("mismatched digit shapes")
        carry = torch.full_like(a[..., 0], self.initial)
        result = []
        for i in range(a.shape[-1]):
            if not self.recurrent:
                carry = torch.full_like(carry, self.initial)
            joint = self.table[a[..., i], self.right[b[..., i]], carry]
            result.append(joint // 2)
            carry = joint % 2
        return torch.stack(result, -1)


@torch.no_grad()
def product_digits(a, b, table, add):
    """Aligned decimal contributions, summed by the supplied learned adder.

    Grade-school place structure is explicitly implemented. Each digit pair
    emits (units,tens) via the trained table (no arithmetic product oracle).
    The balanced sum tree invokes the frozen addition transducer.
    """
    if a.ndim != 2 or b.ndim != 2 or len(a) != len(b) or not a.shape[-1] or not b.shape[-1]:
        raise ValueError("invalid operands")
    if not torch.all((a >= 0) & (a <= 9)) or not torch.all((b >= 0) & (b <= 9)):
        raise ValueError("invalid digit")
    n, m = a.shape[1], b.shape[1]
    width = n + m
    parts = table[a[:, :, None], b[:, None, :]]
    ones = torch.zeros((len(a), n, width), dtype=torch.long)
    tens = torch.zeros_like(ones)
    for i in range(n):
        ones[:, i, i:i+m] = parts[:, i, :, 0]
        tens[:, i, i+1:i+m+1] = parts[:, i, :, 1]
    rows = add(ones, tens)
    while rows.shape[1] > 1:
        paired = add(rows[:, 0:rows.shape[1]//2*2:2], rows[:, 1::2])
        rows = torch.cat((paired, rows[:, -1:]), dim=1) if rows.shape[1] % 2 else paired
    return rows[:, 0]
