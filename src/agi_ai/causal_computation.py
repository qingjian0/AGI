"""Learned finite-state decimal transducer behind an explicit restricted parser.

The parser supplies name binding, operand order and digit boundaries. It does
not subtract, compare magnitudes, provide borrow states or use answer tokens.
This is an opt-in computational component, not a general raw byte model.
"""
import keyword
import re

import torch
from torch import nn
from torch.nn import functional as F

_ASSIGN = re.compile(rb"[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*=[ \t]*(0|[1-9][0-9]*)[ \t]*")
_QUERY = re.compile(rb"[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*-[ \t]*"
                    rb"([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*=>[ \t]*")
_MAX_DIGITS = 64


def operands(prompt: bytes) -> tuple[bytes, bytes]:
    """Consume all input, last-write binding, reject unsupported syntax."""
    if type(prompt) is not bytes:
        raise ValueError("expected raw bytes")
    # A bounded grammar, not arbitrary Python; never execute input.
    lines = prompt.split(b"\n")
    if not 2 <= len(lines) <= 257:
        raise ValueError("unsupported assignment count")
    values = {}
    for line in lines[:-1]:
        match = _ASSIGN.fullmatch(line)
        if match is None:
            raise ValueError("unsupported assignment")
        key, value = match.groups()
        if (keyword.iskeyword(key.decode("ascii")) or key == b"__debug__"
                or len(value) > _MAX_DIGITS):
            raise ValueError("unsupported key or operand width")
        values[key] = value
    match = _QUERY.fullmatch(lines[-1])
    if match is None:
        raise ValueError("unsupported expression")
    a, b = match.groups()
    if a not in values or b not in values:
        raise ValueError("unbound key")
    return values[a], values[b]


def digit_tensor(pairs: list[tuple[bytes, bytes]], width=None) -> torch.Tensor:
    """LSD-first padded digit coordinates, width determined only by inputs."""
    if not pairs:
        raise ValueError("empty pairs")
    if width is None:
        width = max(len(a) for pair in pairs for a in pair)
    if not 1 <= width <= _MAX_DIGITS:
        raise ValueError("invalid width")
    result = []
    for pair in pairs:
        if len(pair) != 2 or any(not a or len(a) > width or not a.isdigit() for a in pair):
            raise ValueError("invalid decimal operands")
        result.append([[c - 48 for c in a[::-1]] + [0] * (width - len(a)) for a in pair])
    return torch.tensor(result, dtype=torch.long)


class DecimalTransducer(nn.Module):
    """A two-state stochastic digit transition with shared parameters.

    T[a,b,s,d,s'] is an unconstrained learned categorical distribution over
    output digit and next latent state, normalized per input digit/state.
    The model receives only two digits and its previous belief. Sign readout
    is learned from final latent state, with no labels for internal states.
    """
    def __init__(self, recurrent: bool = True, terminal_anchor: bool = False):
        super().__init__()
        self.recurrent = recurrent
        self.transition = nn.Parameter(torch.randn(10, 10, 2, 20) * .1)
        self.sign = nn.Parameter(torch.randn(2, 2) * .1)
        if terminal_anchor:
            # Assign terminal state coordinates a sign orientation at init.
            # Both parameters remain learned; no intermediate carry label.
            with torch.no_grad():
                self.sign.copy_(torch.tensor([[1., -1.], [-1., 1.]]))

    def forward(self, digits):
        # Each batch: [batch,2,width], digits carry no answer information.
        if digits.ndim != 3 or digits.shape[1] != 2 or digits.shape[2] < 1:
            raise ValueError("invalid digit tensor")
        # Factor reusable sign/magnitude model: both operand orders run the
        # same cell. No externally computed magnitude comparison at inference.
        digits = torch.cat([digits, digits.flip(1)], dim=0)
        kernel = self.transition.softmax(-1).reshape(10, 10, 2, 10, 2)
        initial = kernel.new_zeros(len(digits), 2)
        initial[:, 0] = 1
        belief = initial
        outputs = []
        for step in range(digits.shape[-1]):
            if not self.recurrent:
                belief = initial
            k = kernel[digits[:, 0, step], digits[:, 1, step]]
            joint = (belief[:, :, None, None] * k).sum(1)
            outputs.append(joint.sum(-1))
            belief = joint.sum(1)
        signs = belief @ self.sign.softmax(-1)
        return torch.stack(outputs, 1), signs

    def objective(self, digits, target_digits, target_signs):
        probabilities, sign = self(digits)
        # Modulo-width output digits are deterministic re-encodings of the
        # final signed answer, not additional intermediate-state labels.
        return (F.nll_loss(probabilities.clamp_min(1e-9).log().flatten(0, 1),
                           target_digits.flatten())
                + F.nll_loss(sign.clamp_min(1e-9).log(), target_signs))

    @torch.no_grad()
    def generate(self, prompts: list[bytes], limit=16) -> list[bytes]:
        if type(limit) is not int or limit < 1:
            raise ValueError("invalid output cap")
        rows = []
        # Group by input-derived natural width: adding padded columns must
        # not alter sign or prediction merely because other prompts are long.
        groups = {}
        for i, prompt in enumerate(prompts):
            try:
                pair = operands(prompt)
            except ValueError:
                rows.append(b"")
                continue
            rows.append(b"")
            groups.setdefault(max(map(len, pair)), []).append((i, pair))
        for width, group in groups.items():
            x = digit_tensor([pair for _, pair in group], width=width)
            prob, sign = self(x.to(self.transition.device))
            values = prob.argmax(-1).tolist()
            negative = sign[:len(group)].argmax(-1).tolist()
            for j, (i, _) in enumerate(group):
                selected = values[j + len(group) * negative[j]]
                # Deterministic formatting, not arithmetic. Do not force EOS
                # within a cap; a too-short cap produces an unterminated output.
                magnitude = bytes(48 + d for d in selected[::-1]).lstrip(b"0") or b"0"
                answer = (b"-" if negative[j] else b"") + magnitude + b"\n"
                rows[i] = answer[:limit]
        return rows
