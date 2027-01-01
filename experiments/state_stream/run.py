"""Verify ordered state continuation on previously seen and masked novel records."""
import json
from pathlib import Path

import torch

from agi_ai.state import RelationState


def main():
    torch.set_num_threads(1)
    rows = []
    for seed in range(5):
        torch.manual_seed(8500 + seed)
        model = RelationState(16, 64).double()
        pairs = torch.randint(64, (8, 1025, 2))
        mask = torch.rand(8, 1025) > 0.2
        padded = pairs.masked_fill(~mask[..., None], -1)
        a = torch.randn(8, 16, 16, dtype=torch.double)
        b = torch.randn_like(a)
        with torch.no_grad():
            full = model.encode(padded, initial_state=a, write_mask=mask)
            other = model.encode(padded, initial_state=b, write_mask=mask)
            for size in (1, 17, 128, 513):
                carry = a
                reset = a
                for p, m in zip(padded.split(size, 1), mask.split(size, 1), strict=True):
                    carry = model.encode(p, initial_state=carry, write_mask=m)
                    reset = model.encode(p, write_mask=m)
                rows.append(
                    {
                        "seed": seed,
                        "chunk": size,
                        "carry_error": float((full - carry).abs().max()),
                        "reset_error": float((full - reset).abs().max()),
                        "carry_diff_norm_ratio": float((full - other).norm() / (a - b).norm()),
                        "observed_writes": int(mask.sum()),
                    }
                )
    print(json.dumps(rows, indent=2))
    path = Path(__file__).with_name("results.json")
    path.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
