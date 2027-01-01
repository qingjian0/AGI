"""Opt-in learned span classification with conditional numeric discovery.

Separators, legal name bytes, digit alphabet, arithmetic family and oracle
carry semantics are supplied. Span labels are supervised; arithmetic is not
learned by the classifier. Inference accepts no caller-supplied span roles.
"""
from dataclasses import dataclass

import numpy as np

from agi_ai.doubling_discovery import discover_by_doubling
from agi_ai.mapping_discovery import Discovery
from agi_ai.raw_numeric import (
    DIGIT,
    EQUAL,
    MINUS,
    NAME,
    PLUS,
    READ,
    SEMICOLON,
    STRUCT,
    VALUE,
    WRITE,
    Span,
    execute_spans,
    softmax,
)

NAMES = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
SPACE = b" \t\r\n"
PUNCT = b"=;+-"
PUNCT_KINDS = dict(zip(PUNCT, (EQUAL, SEMICOLON, PLUS, MINUS), strict=True))
# Features: domain membership, adjacent separator, current punctuation.
FEATURES = 2 + 6 + 6 + 4


def validate_alphabet(symbols: bytes) -> None:
    if len(symbols) < 2 or len(symbols) != len(set(symbols)):
        raise ValueError("invalid digit alphabet")
    if any(b in SPACE + PUNCT for b in symbols):
        raise ValueError("digit alphabet overlaps structure")


def split(raw: bytes, symbols: bytes) -> list[bytes]:
    """Supplied token boundaries only, not variable/value roles."""
    validate_alphabet(symbols)
    pieces = []
    span = bytearray()
    for byte in raw:
        if byte in SPACE + PUNCT:
            if span:
                pieces.append(bytes(span))
                span.clear()
            if byte in PUNCT:
                pieces.append(bytes([byte]))
        elif byte in NAMES or byte in symbols:
            span.append(byte)
        else:
            raise ValueError("unsupported byte")
    if span:
        pieces.append(bytes(span))
    if not pieces:
        raise ValueError("empty input")
    return pieces


def features(pieces: list[bytes], symbols: bytes, contextual: bool = True) -> np.ndarray:
    x = np.zeros((len(pieces), FEATURES))
    markers = [bytes([b]) for b in PUNCT]
    def category(piece):
        return markers.index(piece) if piece in markers else 4
    for i, piece in enumerate(pieces):
        x[i, :2] = [all(b in NAMES for b in piece), all(b in symbols for b in piece)]
        if contextual:
            x[i, 2 + (5 if i == 0 else category(pieces[i - 1]))] = 1
            x[i, 8 + (5 if i + 1 == len(pieces) else category(pieces[i + 1]))] = 1
        if piece in markers:
            x[i, 14 + markers.index(piece)] = 1
    return x


def typed(pieces: list[bytes], roles: list[int], symbols: bytes) -> list[Span]:
    tokens = []
    for piece, role in zip(pieces, roles, strict=True):
        if role == STRUCT and len(piece) == 1 and piece[0] in PUNCT_KINDS:
            kind = PUNCT_KINDS[piece[0]]
        elif role in (READ, WRITE) and all(b in NAMES for b in piece):
            kind = NAME
        elif role == VALUE and all(b in symbols for b in piece):
            kind = DIGIT
        else:
            raise ValueError("invalid predicted role/domain")
        tokens.append(Span(kind, piece))
    return tokens


class SpanRoles:
    """Linear learned role head, 72 parameters; no byte-specific embeddings."""
    def __init__(self, seed: int):
        self.weights = np.random.default_rng(seed).normal(0, .02, (FEATURES, 4))

    def fit(self, x: np.ndarray, y: np.ndarray, *, seed: int, steps: int = 240) -> None:
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            i = rng.integers(len(y), size=128)
            p = softmax(x[i] @ self.weights)
            p[np.arange(len(i)), y[i]] -= 1
            self.weights -= .8 * x[i].T @ p / len(i)

    def classify(self, pieces: list[bytes], symbols: bytes, *, contextual: bool = True) -> list[int]:
        p = softmax(features(pieces, symbols, contextual) @ self.weights)
        if (p.max(axis=1) < .5).any():
            raise ValueError("uncertain role")
        return p.argmax(axis=1).tolist()


def exact_roles(pieces: list[bytes]) -> list[int]:
    """Strong supplied-grammar baseline, not a learned classifier."""
    if len(pieces) < 7 or (len(pieces) - 3) % 4:
        raise ValueError("unsupported syntax")
    return [WRITE, STRUCT, VALUE, STRUCT] * ((len(pieces) - 3) // 4) + [READ, STRUCT, READ]


@dataclass(frozen=True)
class Bridge:
    discovery: Discovery

    @classmethod
    def discover(cls, symbols, observe, calibration, *, budget=4096, alpha=.008):
        validate_alphabet(symbols)
        return cls(discover_by_doubling(symbols, observe, calibration, budget=budget, alpha=alpha))

    def execute(self, raw: bytes, model: SpanRoles | None = None, *, contextual=True) -> bytes:
        mapping = self.discovery.mapping
        if mapping is None:
            raise ValueError("mapping not discovered")
        pieces = split(raw, mapping.symbols)
        roles = exact_roles(pieces) if model is None else model.classify(
            pieces, mapping.symbols, contextual=contextual
        )
        return execute_spans(typed(pieces, roles, mapping.symbols), roles, mapping)
