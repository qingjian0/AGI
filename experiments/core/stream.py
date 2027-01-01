"""Transfer the seed-zero writer to fresh random symbol codes."""

import json
from pathlib import Path

import torch
from interference import route

from agi_ai.capacity import RelationState, bank_encode, hard_lookup
from agi_ai.state import advance, episode


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    root = Path(__file__).parent
    model = RelationState(32, 256)
    model.load_state_dict(
        {
            k: torch.tensor(v)
            for k, v in json.loads((root / "repair.json").read_text())["weights"].items()
        }
    )
    rows = []
    for n in [512, 1024]:
        for seed in range(3):
            torch.manual_seed(60000 + seed)
            model.embedding = torch.nn.Embedding(n, 32)
            pairs, q, t = episode(32, n, n, True)
            keys = (q[:, None] + torch.randint(1, 33, (32, 1024))) % n
            values = torch.randint(n, keys.shape)
            for k, v in zip(keys.T, values.T, strict=True):
                t.scatter_(1, k[:, None], v[:, None])
            stream = torch.cat([pairs, torch.stack([keys, values], 2)], 1)
            ids = torch.arange(n).expand(32, -1)
            last = torch.zeros_like(ids).scatter_reduce_(
                1, stream[:, :, 0], torch.arange(stream.size(1)).expand_as(stream[:, :, 0]), "amax"
            )
            compact = stream[torch.arange(32)[:, None], last.sort().values]
            assert torch.equal(torch.zeros_like(t).scatter_(1, *compact.unbind(2)), t)
            for banks, r in [
                (16, None),
                (16, route(model.embedding.weight, 16)),
                (n // 16, route(model.embedding.weight, n // 16)),
            ]:
                routes = None if r is None else r.expand(32, -1)
                for data in [stream, compact]:
                    s = bank_encode(model, data, banks, routes)
                    row = {
                        "seed": seed,
                        "n": n,
                        "banks": banks,
                        "geometry": r is not None,
                        "writes": data.size(1),
                    }
                    for panel, x in [("gap", q), ("recent", keys[:, -1])]:
                        y = x
                        for d in range(1, 9):
                            y = advance(t, y)
                            if d in [1, 8]:
                                row[panel + str(d)] = int(
                                    (hard_lookup(model, s, x, d, routes) == y).sum()
                                )
                    rows.append(row)
    (root / "stream.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
