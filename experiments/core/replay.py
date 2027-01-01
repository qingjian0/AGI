"""Replay joint checkpoint with banked writes, unchanged learned stop head."""

import json
from pathlib import Path

import torch
from interference import route

from agi_ai.capacity import bank_encode
from agi_ai.core import Core, evaluate, graph


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    root = Path(__file__).parent
    report = json.loads((root / "metrics.json").read_text())
    m = Core(report["width"])
    m.load_state_dict(
        {k: torch.tensor(v) for k, v in json.loads((root / "core.json").read_text()).items()}
    )
    for k, v in evaluate(m, 0).items():
        assert abs(report["rows"][1][k] - v) < 1e-5
    rows = []
    for banks in [1, 4, 16]:
        for geometry in [False, True] if banks > 1 else [False]:
            r = route(m.embedding.weight, banks) if geometry else torch.arange(256) % banks
            for length in [3, 6, 12]:
                torch.manual_seed(140000 + length)
                edges, nodes, k = graph(512, length)
                state = bank_encode(m, edges, banks, r.expand(512, -1))
                x = nodes[:, 0]
                first = torch.full_like(x, -1)
                for i in range(length + 1):
                    logits, h = m.edge(state[torch.arange(len(x)), r[x + 128 * k]], x, k)
                    first = torch.where((first < 0) & (h > 0), i, first)
                    if i < length:
                        x = logits.argmax(1)
                right = x == nodes[:, -1]
                rows.append(
                    {
                        "banks": banks,
                        "geometry": geometry,
                        "length": length,
                        "oracle_depth": int(right.sum()),
                        "learned_stop": int((right & (first == length)).sum()),
                    }
                )
    (root / "replay.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
