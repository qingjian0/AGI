"""Stress test frozen seed zero against an explicit orthogonal codebook."""

import json
from pathlib import Path

import torch

from agi_ai.state import RelationState, advance, delayed


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(390001)
    root = Path(__file__).parent
    model = RelationState()
    model.load_state_dict(
        {k: torch.tensor(v) for k, v in json.loads((root / "weights.json").read_text()).items()}
    )
    control = RelationState()
    control.embedding.weight.copy_(torch.eye(12, 16))
    control.score[-1].bias.fill_(40)
    pairs, q, table = delayed(512)
    result = {}
    for gap in (43, 128, 512, 2048):
        # Only other keys are updated. The queried value must survive.
        k = (q[:, None] + torch.randint(1, 12, (512, gap - 43))) % 12
        seq = torch.cat([pairs, torch.stack([k, torch.randint_like(k, 12)], 2)], 1)
        result[gap] = {}
        for name, m in [("trained", model), ("orthogonal", control)]:
            logits = m.lookup(m.encode(seq), q, 1)
            result[gap][name] = int((logits.argmax(1) == advance(table, q)).sum())
    print(result)
    (root / "stress.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
