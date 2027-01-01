"""Raw ASCII lexical-span role model; syntax, roles and outputs not parsed."""
import torch
from torch import nn

# Supplied lexical vocabulary, not a Python grammar.
WORDS = {b"if": 130, b"else": 131, b"out": 132}
IDENT = 129
PAD = 128
LIMIT = 40


def lexical(raw: bytes, *, first_only=False):
    """Recognize contiguous ASCII letter spans; retain exact local identities.

    No AST or role tags at inference. Whitespace is discarded (restricted
    grammar only), so this is intentionally not a general Python lexer.
    """
    tokens, names, starts = [], [], []
    i = 0
    while i < len(raw):
        start = i
        byte = raw[i]
        if bytes([byte]).isspace():
            i += 1
            continue
        if 97 <= byte <= 122 or 65 <= byte <= 90:
            i += 1
            while i < len(raw) and (97 <= raw[i] <= 122 or 65 <= raw[i] <= 90):
                i += 1
            name = raw[start:i]
            kind = WORDS.get(name, IDENT)
            identity = name[:1] if first_only else name
            names.append(identity if kind == IDENT else None)
        else:
            if not 0 <= byte < 128:
                raise ValueError("ASCII required")
            i += 1
            kind = byte
            names.append(None)
        tokens.append(kind)
        starts.append(start)
    if len(tokens) > LIMIT:
        raise ValueError("too many lexical spans")
    ids = tokens + [PAD] * (LIMIT-len(tokens))
    eq = [[float(a is not None and a == b) for b in names] for a in names]
    relation = torch.zeros(LIMIT, LIMIT)
    relation[:len(names), :len(names)] = torch.tensor(eq)
    return torch.tensor(ids), relation, starts


class LexicalBinding(nn.Module):
    """Learn nine role pointers and compare/parity; lexical equality supplied."""

    def __init__(self, width=24):
        super().__init__()
        self.embedding = nn.Embedding(133, width, padding_idx=PAD)
        self.context = nn.GRU(width, width, batch_first=True, bidirectional=True)
        self.roles = nn.Linear(2*width, 9)
        self.compare = nn.Sequential(nn.Linear(3*width, 48), nn.GELU(), nn.Linear(48, 1))
        self.parity = nn.Linear(width, 1)

    def forward(self, ids, equality, *, return_roles=False):
        e = self.embedding(ids)
        x, _ = self.context(e)
        scores = self.roles(x).transpose(1, 2).masked_fill(ids[:, None] == PAD, -1e4)
        a = scores.softmax(-1)
        slots = a @ e
        # Role-conditioned exact lexical match likelihood; no supplied roles.
        keys, refs = a[:, [0, 2]], a[:, [4, 5, 7, 8]]
        affinity = refs @ equality @ keys.transpose(1, 2)
        reads = (16*affinity).softmax(-1) @ slots[:, [1, 3]]
        gate = self.compare(torch.cat((reads[:, 0], reads[:, 1], slots[:, 6]), -1)).sigmoid()
        parity = self.parity(reads[:, 2:]).sigmoid().squeeze(-1)
        p = gate[:, 0]*parity[:, 0] + (1-gate[:, 0])*parity[:, 1]
        z = torch.logit(p.clamp(1e-5, 1-1e-5))
        return (z, scores) if return_roles else z
