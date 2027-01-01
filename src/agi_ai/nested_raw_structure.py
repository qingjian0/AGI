"""Lexical equality messages without role or syntax tree supervision."""
import torch
from torch import nn

PAD = 128
WORDS = {b"if": 130, b"else": 131, b"out": 132}
LIMIT = 112


def lexical_events(text):
    """Supplied ASCII lexical boundaries and local identifier ranks only."""
    ids, names = [], {}
    raw = text.encode("ascii")
    i = 0
    while i < len(raw):
        c = raw[i]
        if chr(c).isspace():
            i += 1
            continue
        if chr(c).isalpha():
            j = i + 1
            while j < len(raw) and chr(raw[j]).isalpha():
                j += 1
            name = raw[i:j]
            if name in WORDS:
                ident = WORDS[name]
            else:
                ident = names.setdefault(name, 133 + len(names))
                if ident > 140:
                    raise ValueError("too many identifiers")
            ids.append(ident)
            i = j
        else:
            ids.append(c)
            i += 1
    if len(ids) > LIMIT:
        raise ValueError("too many tokens")
    return torch.tensor(ids + [PAD] * (LIMIT - len(ids)))


class RawNestedBinding(nn.Module):
    """Same trainable weights; relational ablation masks cross-span identity."""
    def __init__(self, width=24, relational=True):
        super().__init__()
        self.relational = relational
        self.embedding = nn.Embedding(141, width, padding_idx=PAD)
        self.first = nn.GRU(width, width, batch_first=True, bidirectional=True)
        self.second = nn.GRU(4 * width, width, batch_first=True)
        self.readout = nn.Linear(width, 1)

    def forward(self, ids):
        # Crop to longest non-padding sequence; all arms share lengths.
        lengths = ids.ne(PAD).sum(1)
        ids = ids[:, :int(lengths.max())]
        h, _ = self.first(self.embedding(ids))
        relation = ids[:, :, None].eq(ids[:, None, :]) & ids[:, :, None].ge(133)
        diag = torch.eye(ids.size(1), device=ids.device, dtype=torch.bool)[None]
        relation = relation | diag if self.relational else diag.expand(len(ids), -1, -1)
        mean = relation.to(h.dtype)
        mean = mean / mean.sum(-1, keepdim=True)
        z, _ = self.second(torch.cat((h, mean @ h), -1))
        return self.readout(z[torch.arange(len(ids), device=ids.device), lengths - 1]).squeeze(-1)
