"""Two independent cycle maps, with balanced or colliding key assignments."""

import json
from pathlib import Path

import torch

from agi_ai.capacity import RelationState, balanced_routes, bank_encode, hard_lookup
from agi_ai.state import advance


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    root = Path(__file__).parent
    out = []
    n = 256
    for width in (16, 32):
        for learned in (False, True):
            torch.manual_seed(0)
            m = RelationState(width, 256)
            if learned:
                weights = json.loads((root / f"weights_{width}.json").read_text())
                m.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
            for layout in ("spread", "collide", "repair"):
                torch.manual_seed(7331)
                base = torch.randint(16, (n, 1))
                ids = (base + torch.arange(16) * (1 if layout == "spread" else 16)) % 256
                actions = torch.randint(2, (n, 32))
                pairs = []
                tables = []
                for _ in range(2):
                    k = ids.gather(1, torch.rand(n, 16).argsort(1))
                    v = k.roll(-1, 1)
                    pairs.append(torch.stack([k, v], -1))
                    tables.append(torch.zeros(n, 256, dtype=torch.long).scatter_(1, k, v))
                truth = ids[:, 0]
                pred = truth
                routes = balanced_routes(pairs[0], 16) if layout == "repair" else None
                states = [bank_encode(m, p, 16, routes) for p in pairs]
                exact = torch.zeros(n, 2, 256, dtype=torch.uint8)
                for i, p in enumerate(pairs):
                    exact[:, i].scatter_(1, p[:, :, 0], p[:, :, 1].byte())
                control = truth
                scores = {}
                for i, action in enumerate(actions.T, 1):
                    truth = torch.where(
                        action.bool(), advance(tables[1], truth), advance(tables[0], truth)
                    )
                    control = exact[torch.arange(n), action, control].long()
                    assert torch.equal(control, truth)
                    pred = torch.where(
                        action.bool(),
                        hard_lookup(m, states[1], pred, 1, routes),
                        hard_lookup(m, states[0], pred, 1, routes),
                    )
                    if i in (1, 2, 8, 32):
                        scores[i] = int((pred == truth).sum())
                out.append(
                    {
                        "width": width,
                        "learned": learned,
                        "layout": layout,
                        "n": n,
                        "correct": scores,
                    }
                )
                print(width, learned, layout, scores)
    (root / "challenge.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
