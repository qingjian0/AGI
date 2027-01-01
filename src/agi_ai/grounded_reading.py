"""Real CPython documentation retrieval across source-held contrastive pairs.

The notes are extracted statically from allowlisted stdlib source ASTs. Questions
are authored paraphrases, not arbitrary execution. Each note is addressed by an
ephemeral citation; a separate registry maps citations to real qualified names.
The model receives only raw UTF-8 bytes and generates the complete name.
"""
from __future__ import annotations

import ast
import hashlib
import math
import random
import re
import sys
import sysconfig
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# two alternative queries per documented operation: each states a fact in the
# opening doc paragraph, rather than mentioning the function name.
TRAIN = (
    ("statistics", "mean", "median",
     ("arithmetic average of observations", "sample arithmetic average"),
     ("middle numeric observation", "middle value of numeric observations")),
    ("statistics", "variance", "pvariance",
     ("estimate spread of a sample", "sample squared-deviation statistic"),
     ("spread of an entire population", "population squared-deviation statistic")),
    ("statistics", "mode", "multimode",
     ("single most common discrete value", "one most frequent nominal observation"),
     ("list of all highest frequency values", "all most frequently occurring values")),
    ("textwrap", "wrap", "fill",
     ("paragraph into a list of short lines", "return wrapped lines as a list"),
     ("wrap paragraph as one new string", "return filling as a string")),
    ("textwrap", "dedent", "indent",
     ("remove shared leading whitespace", "strip common beginning spaces"),
     ("insert prefix before chosen lines", "add prefix to selected rows")),
    ("json/__init__", "dump", "dumps",
     ("serialize an object into a writable stream", "write JSON to file object"),
     ("serialize an object into a string", "return JSON text")),
    ("json/__init__", "load", "loads",
     ("read a JSON document from a stream", "deserialize from readable file"),
     ("parse JSON from a string or bytes", "deserialize from byte sequence")),
    ("base64", "b64encode", "b64decode",
     ("convert bytes to Base64 representation", "encode bytes using Base64"),
     ("reverse the Base64 representation", "decode Base64 encoded input")),
    ("base64", "b16encode", "b16decode",
     ("convert bytes to Base16 representation", "encode bytes using Base16"),
     ("reverse the Base16 representation", "decode Base16 encoded input")),
    ("fnmatch", "filter", "translate",
     ("collect names that satisfy the pattern", "list matching elements of iterable"),
     ("convert a shell pattern into a regex", "produce a regular expression from pattern")),
)
HELD = (
    ("calendar", "isleap", "leapdays",
     ("Boolean test for a leap year", "decide whether a year is leap"),
     ("count leap years in a range", "number of leap years between bounds")),
    ("calendar", "weekday", "monthrange",
     ("day of week for a given date", "weekday of a specific day"),
     ("first weekday and length of month", "first day and number of days in a month")),
    ("posixpath", "basename", "dirname",
     ("last component of a filesystem path", "final part of a pathname"),
     ("directory component of a pathname", "directory portion of path")),
    ("posixpath", "abspath", "relpath",
     ("convert path into absolute form", "give the absolute path"),
     ("produce a relative path", "give the relative version of path")),
    ("html/__init__", "escape", "unescape",
     ("convert special symbols to HTML-safe sequences", "make special text characters HTML safe"),
     ("decode named and numeric character references", "replace character references by Unicode")),
    ("difflib", "unified_diff", "context_diff",
     ("line comparison in unified delta format", "generate a unified diff of lines"),
     ("line comparison in context delta format", "generate a context diff of lines")),
)


@dataclass(frozen=True)
class Note:
    name: str
    doc: str
    source: str
    digest: str


@dataclass(frozen=True)
class Example:
    prompt: bytes
    scrambled: bytes
    answer: bytes
    desired: str
    excluded: str
    notes: tuple[Note, Note]
    registry_names: tuple[str, str]


def load_notes():
    """Read exact local stdlib sources; only AST literal docstrings are used."""
    root = Path(sysconfig.get_path("stdlib"))
    result = {}
    for module, a, b, *_ in TRAIN + HELD:
        raw = (root / (module + ".py")).read_bytes()
        tree = ast.parse(raw)
        funcs = {n.name: ast.get_docstring(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in (a, b):
            doc = funcs[name]
            if not doc:
                raise ValueError(f"missing documentation {module}.{name}")
            opening = " ".join(doc.split("\n\n")[0].split())
            qualified = module.replace("/__init__", "").replace("/", ".") + "." + name
            result[module, name] = Note(qualified, opening, module, hashlib.sha256(raw).hexdigest())
    return result


def source_manifest(notes):
    return {
        "python": sys.version,
        "train": sorted({x[0] for x in TRAIN}),
        "held": sorted({x[0] for x in HELD}),
        "sources": {n.source: n.digest for n in notes.values()},
        "documentation": {n.name: hashlib.sha256(n.doc.encode()).hexdigest()
                          for n in notes.values()},
    }


def pair(notes, contrast, rng, variant=None):
    """Matched pair: same registry and notes, opposite query clauses.

    Query bytes are a true multiset match. Names and corpus provenance do not
    distinguish which operation is requested. Scrambled control preserves
    each document's UTF-8 byte count and multiset, but removes word order.
    """
    module, left, right, ql, qr = contrast
    docs = (notes[module, left], notes[module, right])
    tags = rng.sample([f"{a}{b}" for a in "bcdfghjklmn" for b in "pqrstvwxyz"], 2)
    indices = [0, 1]
    rng.shuffle(indices)
    registry = b"Registry:\n" + b"".join(
        f"{tags[i]} = {docs[i].name}\n".encode() for i in indices)
    names = tuple(docs[i].name for i in indices)
    rng.shuffle(indices)
    rendered = []
    for shuffled in (False, True):
        parts = []
        for i in indices:
            raw = docs[i].doc.encode()
            body = bytes(sorted(raw)) if shuffled else raw
            parts.append(tags[i].encode() + b": " + body + b"\n")
        rendered.append(registry + b"Notes:\n" + b"".join(parts))
    variants = (rng.randrange(2), rng.randrange(2)) if variant is None else (variant, variant)
    desc = (ql[variants[0]], qr[variants[1]])
    examples = []
    for i in range(2):
        query = f"Requested: {desc[i]}; not: {desc[1-i]}.\nFunction: ".encode()
        examples.append(Example(rendered[0]+query, rendered[1]+query,
                                (docs[i].name+"\n").encode(), desc[i], desc[1-i],
                                docs, names))
    return tuple(examples)


def panel(notes, split, seed, per_contrast=12, variant=None):
    pool = TRAIN if split == "train" else HELD if split == "held" else None
    if pool is None or per_contrast < 1:
        raise ValueError("invalid split or panel size")
    rng = random.Random(seed)
    rows = [pair(notes, c, rng, variant) for c in pool for _ in range(per_contrast)]
    return rows


def panel_digest(rows):
    h = hashlib.sha256()
    for group in rows:
        for r in group:
            h.update(r.prompt+b"\x00"+r.answer+b"\x00")
    return h.hexdigest()


def _words(text):
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def _grams(text, n=3):
    text = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return Counter(text[i:i+n] for i in range(len(text)-n+1))


class LexicalGrounder:
    """Train-document IDF plus contrastive text similarity to prompt notes.

    Uses only provided test notes and train fitted term weights. Unlike
    memorization of train answers it can return a previously unseen name.
    """
    def __init__(self, train_notes):
        bags = [_words(n.doc) for n in train_notes]
        df = Counter(w for bag in bags for w in bag)
        self.idf = {w: math.log((len(bags)+1)/(v+1))+1 for w, v in df.items()}
        self.default = math.log(len(bags)+1)+1

    def _sim(self, x, y):
        wa, wb = _words(x), _words(y)
        a = {k: v*self.idf.get(k, self.default) for k, v in wa.items()}
        b = {k: v*self.idf.get(k, self.default) for k, v in wb.items()}
        def cosine(a, b):
            scale = math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
            return sum(v*b.get(k, 0) for k, v in a.items()) / scale if scale else 0.
        return cosine(a, b) + cosine(_grams(x), _grams(y))

    def guess(self, example):
        # Positive and negative clauses both matter.
        score = [self._sim(example.desired, d.doc)-self._sim(example.excluded, d.doc)
                 for d in example.notes]
        best = max(range(len(score)), key=score.__getitem__)
        return (example.notes[best].name+"\n").encode()


def encode(examples, *, scrambled=False):
    """Teacher-forced complete answer loss only, no task-specific head."""
    import torch
    prompts = [e.scrambled if scrambled else e.prompt for e in examples]
    width = max(len(p)+len(e.answer)-1 for p, e in zip(prompts, examples, strict=True))
    x = torch.zeros((len(examples), width), dtype=torch.long)
    y = torch.zeros_like(x)
    valid = torch.zeros_like(x, dtype=torch.bool)
    target = torch.zeros_like(valid)
    for i, (p, ex) in enumerate(zip(prompts, examples, strict=True)):
        raw = p+ex.answer
        size = len(raw)-1
        x[i,:size] = torch.tensor(list(raw[:-1]))
        y[i,:size] = torch.tensor(list(raw[1:]))
        valid[i,:size] = True
        target[i,len(p)-1:size] = True
    return x, y, valid, target
