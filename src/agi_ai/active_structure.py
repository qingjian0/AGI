"""A one-query text environment with latent values and reward-only policy learning."""
import hashlib
import itertools
from dataclasses import dataclass

ACTIONS = b"ABCD"
VALUES = b"0123"
KNOWN = b"klmnop"
NOVEL = b"qrstuv"


def layouts(split):
    if split not in ("train", "held", "novel"):
        raise ValueError("unknown split")
    symbols = NOVEL if split == "novel" else KNOWN
    rows = tuple(bytes(p) for p in itertools.permutations(symbols, 4))
    if split == "novel":
        return rows
    return tuple(row for row in rows
                 if (hashlib.sha256(row).digest()[0] % 4 != 0) == (split == "train"))


@dataclass(frozen=True)
class Episode:
    keys: bytes
    values: bytes
    goal: int

    def __post_init__(self):
        if (len(self.keys) != 4 or len(set(self.keys)) != 4
                or len(self.values) != 4 or any(v not in VALUES for v in self.values)
                or self.goal not in self.keys):
            raise ValueError("invalid hidden world")

    def prompt(self):
        return b"goal " + bytes([self.goal]) + b"; slots " + self.keys + b"; ask:"

    def observe(self, action):
        if action not in range(4):
            raise ValueError("invalid query")
        return self.prompt() + bytes([ACTIONS[action]]) + b"=" + bytes([self.values[action]]) + b"; goal value:"

    def answer(self):
        return self.values[self.keys.index(self.goal)]

    def intervene(self):
        vals = bytearray(self.values)
        pos = self.keys.index(self.goal)
        vals[pos] = VALUES[(VALUES.index(vals[pos]) + 1) % 4]
        return Episode(self.keys, bytes(vals), self.goal)


def sample(rng, available):
    keys = rng.choice(available)
    return Episode(keys, bytes(rng.choices(VALUES, k=4)), rng.choice(keys))
