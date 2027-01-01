"""Learned byte/span roles feeding the shared reader and numeric cognition.

The supplied grammar is deliberately small: assignments separated by semicolons,
then two bound names and a single + or -. Byte roles are learned; the grammar,
exact key-match feature, and width/sign arithmetic are explicit priors.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agi_ai.numeric_cognition import Mapping

NAME, DIGIT, SPACE, EQUAL, SEMICOLON, PLUS, MINUS, BOUNDARY = range(8)
WRITE, READ, VALUE, STRUCT = range(4)
Reader = Callable[[list[list[float]]], int]


@dataclass
class Span:
    kind: int
    raw: bytes


def role_features(tokens: Sequence[Span], contextual: bool = True) -> np.ndarray:
    """One nearby lexical span on each side, not a fixed name vocabulary."""
    kinds = [BOUNDARY, *(s.kind for s in tokens), BOUNDARY]
    x = np.zeros((len(tokens), 24))
    for i in range(len(tokens)):
        x[i, kinds[i + 1] + 8] = 1
        if contextual:
            x[i, kinds[i]] = 1
            x[i, kinds[i + 2] + 16] = 1
    return x


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class RawNumeric:
    """Two supervised, independently trained softmax heads, no pretrained weights."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.lex = rng.normal(0, 0.02, (256, 7))
        self.role = rng.normal(0, 0.02, (24, 4))
        self.seen = np.zeros(256, dtype=bool)

    def tokenize(self, raw: bytes, *, contextual: bool = True) -> tuple[list[Span], list[int]]:
        if not raw:
            raise ValueError("empty input")
        ids = np.frombuffer(raw, dtype=np.uint8)
        if not self.seen[ids].all():
            raise ValueError("unseen raw byte")
        probs = softmax(self.lex[ids])
        if (probs.max(axis=1) < 0.6).any():
            raise ValueError("uncertain lexical role")
        # Preserve whitespace boundaries to fail closed on malformed split names.
        tokens: list[Span] = []
        separated = True
        for byte, kind in zip(raw, probs.argmax(axis=1).tolist(), strict=True):
            if kind == SPACE:
                separated = True
                continue
            if (
                tokens and not separated and kind in (NAME, DIGIT)
                and tokens[-1].kind == kind
            ):
                tokens[-1].raw += bytes([byte])
            else:
                tokens.append(Span(kind, bytes([byte])))
            separated = False
        if not tokens:
            raise ValueError("no tokens")
        p = softmax(role_features(tokens, contextual) @ self.role)
        if (p.max(axis=1) < 0.5).any():
            raise ValueError("uncertain span role")
        return tokens, p.argmax(axis=1).tolist()

    def execute(
        self, raw: bytes, mapping: Mapping, *, reader: Reader | None = None,
        contextual: bool = True,
    ) -> bytes:
        tokens, roles = self.tokenize(raw, contextual=contextual)
        return execute_spans(tokens, roles, mapping, reader=reader)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, lex=self.lex, role=self.role, seen=self.seen)

    @classmethod
    def load(cls, path: Path) -> RawNumeric:
        model = cls()
        with np.load(path, allow_pickle=False) as data:
            model.lex = data["lex"]
            model.role = data["role"]
            model.seen = data["seen"]
        if (
            model.lex.shape != (256, 7) or model.role.shape != (24, 4)
            or model.seen.shape != (256,) or model.seen.dtype != np.bool_
            or not np.isfinite(model.lex).all() or not np.isfinite(model.role).all()
        ):
            raise ValueError("invalid weights")
        return model


def binding_features(records: Sequence[tuple[bytes, bytes]], query: bytes) -> list[list[float]]:
    """Five feature columns match UnifiedModel's shared episodic reader."""
    return [
        [float(name == query), 1.0 - i / max(1, len(records) - 1), 0.0, 0.0, 1.0]
        for i, (name, _) in enumerate(records)
    ]


def bind(
    records: Sequence[tuple[bytes, bytes]], query: bytes, reader: Reader | None = None,
) -> bytes:
    features = binding_features(records, query)
    eligible = [i for i, row in enumerate(features) if row[0] == 1]
    if not eligible:
        raise ValueError("undefined name")
    # Fixed-reader baseline: latest exact binding; a supplied reader may prefer old data.
    i = eligible[-1] if reader is None else reader(features)
    if i not in eligible:
        raise ValueError("reader selected nonmatching key")
    return records[i][1]


def shared_reader(model) -> Reader:
    """Adapter for the current UnifiedModel (index values, 5 input columns)."""
    import torch

    from agi_ai.unified import HybridModel, UnifiedModel

    def read(features: list[list[float]]) -> int:
        device = next(model.parameters()).device
        with torch.no_grad():
            x = torch.tensor([features], dtype=torch.float32, device=device)
            indices = torch.arange(len(features), device=device).unsqueeze(0)
            # Record indices are not byte vocabulary classes; 256 records must
            # not accidentally select HybridModel’s byte-generation head.
            if isinstance(model, HybridModel):
                probs = UnifiedModel.forward(model, x, indices, len(features))
            else:
                probs = model(x, indices, len(features))
            return int(probs.argmax(1).item())
    return read


def execute_spans(
    tokens: Sequence[Span], roles: Sequence[int], mapping: Mapping, *, reader: Reader | None = None,
) -> bytes:
    """Check supplied grammar against predicted roles; never infer missing tokens."""
    n = len(tokens)
    if n < 7 or (n - 3) % 4 or len(roles) != n:
        raise ValueError("unsupported syntax")
    records = []
    for i in range(0, n - 3, 4):
        if [s.kind for s in tokens[i:i + 4]] != [NAME, EQUAL, DIGIT, SEMICOLON]:
            raise ValueError("invalid assignment")
        if list(roles[i:i + 4]) != [WRITE, STRUCT, VALUE, STRUCT]:
            raise ValueError("invalid learned assignment roles")
        records.append((tokens[i].raw, tokens[i + 2].raw))
    a, op, b = tokens[-3:]
    if [a.kind, b.kind] != [NAME, NAME] or op.kind not in (PLUS, MINUS):
        raise ValueError("unsupported expression")
    if list(roles[-3:]) != [READ, STRUCT, READ]:
        raise ValueError("invalid learned read roles")
    left, right = bind(records, a.raw, reader), bind(records, b.raw, reader)
    zero = bytes([mapping.symbols[mapping.values.index(0)]])
    width = max(len(left), len(right))
    left = zero * (width - len(left)) + left
    right = zero * (width - len(right)) + right
    result, carry = mapping.execute("+" if op.kind == PLUS else "-", left, right)
    if carry and op.kind == PLUS:
        result = bytes([mapping.symbols[mapping.values.index(1)]]) + result
    elif carry:
        result, _ = mapping.execute("-", right, left)
        return b"-" + (result.lstrip(zero) or zero)
    return result.lstrip(zero) or zero
