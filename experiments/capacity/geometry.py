"""Post-hoc diagnostic on fresh cycles. Allocate equal-size banks by key similarity."""

import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from agi_ai.capacity import RelationState, bank_encode, hard_lookup, sample
from agi_ai.state import advance


def partition(e):
    gram = (normalize(e) @ normalize(e).T).square()
    groups = torch.zeros(256, 16)
    for i in range(256):
        cost = gram[i] @ groups
        cost[groups.sum(0) >= 16] = torch.inf
        groups[i, cost.argmin()] = 1
    return groups.argmax(1).byte()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    root = Path(__file__).parent
    rows = []
    for width in (16, 32):
        for trained in (False, True):
            torch.manual_seed(0)
            model = RelationState(width, 256)
            if trained:
                weights = json.loads((root / f"weights_{width}.json").read_text())
                model.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
            route = partition(model.embedding.weight)
            assert torch.equal(route.long().bincount(), torch.full((16,), 16))
            for seed in range(3):
                torch.manual_seed(991000 + seed)
                pairs, q, t = sample(128, 256, 256, True)
                for method, r in [("modulo", None), ("geometry", route.expand(128, -1))]:
                    s = bank_encode(model, pairs, 16, r)
                    truth = q
                    hits = []
                    for d in range(1, 33):
                        truth = advance(t, truth)
                        if d in (1, 8, 32):
                            hits.append(int((hard_lookup(model, s, q, d, r) == truth).sum()))
                    rows.append([width, trained, seed, method, hits])
            for method in ("modulo", "geometry"):
                print(
                    width,
                    trained,
                    method,
                    torch.tensor([r[-1] for r in rows[-6:] if r[3] == method]).sum(0).tolist(),
                )
    (root / "geometry.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
