"""Source-separated CPython bytes and raw answer-only task supervision.

Semantic examples invoke a small fixed set of trusted Python callables offline.
They are generated calls to real APIs, not natural-language understanding or
arbitrary program execution. Memory and correction examples are synthetic.
"""

import hashlib
import random
import sysconfig
from pathlib import Path

import torch

TRAIN = ("collections/__init__", "copy", "enum", "fractions", "heapq", "inspect", "shlex")
HELD = ("dis", "weakref", "dataclasses")
TRAIN_FUNCTIONS = ("isalpha", "isdigit", "islower", "isupper", "startswith", "isleap")
HELD_FUNCTIONS = ("isalnum", "isspace", "endswith", "isabs")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _semantic(family, rng):
    """Pair one true and false call, checking outcomes via trusted CPython APIs."""
    import calendar
    import posixpath

    token = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz") for _ in range(rng.randint(3, 9)))
    digit = "".join(rng.choice("0123456789") for _ in range(len(token)))
    if family == "isleap":
        year = 4 * rng.randrange(400, 800)
        while not calendar.isleap(year):
            year += 4
        cases = (year, year + 1)
        values = [(f"calendar.isleap({x})", calendar.isleap(x)) for x in cases]
    elif family == "isabs":
        cases = ("/" + token, token)
        values = [(f"posixpath.isabs({x!r})", posixpath.isabs(x)) for x in cases]
    elif family in ("startswith", "endswith"):
        cases = ((token + digit, token), (token + digit, digit))
        method = str.startswith if family == "startswith" else str.endswith
        values = [(f"{x!r}.{family}({p!r})", method(x, p)) for x, p in cases]
    else:
        table = {
            "isalpha": (str.isalpha, token, token + digit),
            "isdigit": (str.isdigit, digit, digit + token),
            "islower": (str.islower, token, token.upper()),
            "isupper": (str.isupper, token.upper(), token),
            "isalnum": (str.isalnum, token + digit, token + "!" + digit),
            "isspace": (str.isspace, " " * len(token), " " * len(token) + token),
        }
        method, a, b = table[family]
        values = [(f"{x!r}.{family}()", method(x)) for x in (a, b)]
    assert len(values) == 2 and {y for _, y in values} == {False, True}
    out = [(f"{x} -> ".encode(), b"1" if y else b"0") for x, y in values]
    rng.shuffle(out)
    return out


def _memory(rng, correction=False, held=False):
    """Synthetic raw histories: fresh names/values each episode."""
    alphabet = "abcdefghjkmnpqrstuvwxyz"
    n = 4 if held else 3
    keys = rng.sample(list(alphabet), n)
    vals = [str(rng.randrange(10)) for _ in keys]
    query = rng.randrange(n)
    records = [f"{k}={v}" for k, v in zip(keys, vals, strict=True)]
    if correction:
        changed = query if rng.random() < .5 else rng.choice([i for i in range(n) if i != query])
        distractor = rng.choice([i for i in range(n) if i not in (query, changed)])
        edits = [changed, distractor]
        rng.shuffle(edits)
        for i in edits:
            revised = str((int(vals[i]) + rng.randrange(1, 10)) % 10)
            records.append(f"{keys[i]}={revised}")
            vals[i] = revised
    return (";".join(records) + f";{keys[query]}?").encode(), vals[query].encode()


class SequenceData:
    """Finite disjoint code documents and deterministic raw-byte batches."""

    def __init__(self, seed=13, context=128):
        if context < 64:
            raise ValueError("context must be at least 64")
        self.context = context
        self.rng = {
            "train": random.Random(seed),
            "held": random.Random(seed + 1000003),
        }
        root = Path(sysconfig.get_path("stdlib"))
        self.docs = {n: (root / (n + ".py")).read_bytes() for n in TRAIN + HELD}
        # Exclude held windows containing a full 32-byte substring also present
        # in any train document. Smaller overlaps may remain; report this.
        train_grams = {
            raw[i:i+32] for n in TRAIN for raw in [self.docs[n]]
            for i in range(len(raw) - 31)
        }
        self.held_starts = {}
        for n in HELD:
            raw = self.docs[n]
            # Prefix sum over positions containing a matching 32-byte gram.
            prefix = [0]
            for i in range(len(raw) - 31):
                prefix.append(prefix[-1] + (raw[i:i+32] in train_grams))
            starts = [i for i in range(len(raw)-context)
                      if prefix[i+context-30] == prefix[i]]
            if not starts:
                raise ValueError(f"no independent held windows for {n}")
            self.held_starts[n] = starts

    def manifest(self):
        return {
            "context": self.context, "train_modules": list(TRAIN), "held_modules": list(HELD),
            "sources": {k: {"sha256": _sha(v), "bytes": len(v)}
                        for k,v in self.docs.items()},
            "train_windows": sum(len(self.docs[n])-self.context for n in TRAIN),
            "held_windows": {k: len(v) for k,v in self.held_starts.items()},
            "overlap_screen_bytes": 32,
            "semantic_train": list(TRAIN_FUNCTIONS), "semantic_held": list(HELD_FUNCTIONS),
            "semantic_scope": "generated calls to trusted real CPython functions, Boolean labels",
            "synthetic_tasks": ["memory", "correction"],
        }

    def batch(self, task, split="train", batch_size=32, rng=None):
        if split not in self.rng:
            if split == "test":
                split = "held"
            else:
                raise ValueError("unknown split")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        rng = self.rng[split] if rng is None else rng
        t = self.context
        rows = []
        if task == "language":
            modules = TRAIN if split == "train" else HELD
            for _ in range(batch_size):
                n = rng.choice(modules)
                raw = self.docs[n]
                i = (rng.randrange(len(raw)-t) if split == "train"
                     else rng.choice(self.held_starts[n]))
                sequence = raw[i:i+t+1]
                rows.append((sequence[:-1], sequence[1:], [True]*t))
        elif task in ("semantic", "memory", "correction"):
            examples = []
            if task == "semantic":
                families = TRAIN_FUNCTIONS if split == "train" else HELD_FUNCTIONS
                if batch_size % 2:
                    raise ValueError("semantic batch size must be even for balanced pairs")
                while len(examples) < batch_size:
                    examples.extend(_semantic(rng.choice(families), rng))
            else:
                examples = [_memory(rng, task == "correction", split == "held")
                            for _ in range(batch_size)]
            for prompt, answer in examples:
                if not prompt or len(prompt)+len(answer) > t+1:
                    raise ValueError("example does not fit context")
                seq = prompt + answer
                n = len(seq)-1
                pad = bytes(t-n)
                rows.append((seq[:-1]+pad, seq[1:]+pad,
                             [False]*(len(prompt)-1)+[True]*len(answer)+[False]*(t-n)))
        else:
            raise ValueError("unknown task")
        return (torch.tensor([list(r[0]) for r in rows], dtype=torch.long),
                torch.tensor([list(r[1]) for r in rows], dtype=torch.long),
                torch.tensor([r[2] for r in rows], dtype=torch.bool))
