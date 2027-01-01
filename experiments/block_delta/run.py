"""CPU timing of the matched Core delta recurrence and blocked solve."""
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from agi_ai.block_delta import BlockDeltaCore
from agi_ai.core import Core


def measure(model, pairs, mask, carry, gradient, repeats=3):
    def run():
        model.zero_grad(set_to_none=True)
        if gradient:
            out = model.encode(pairs, initial_state=carry, write_mask=mask)
            out.square().mean().backward()
        else:
            with torch.no_grad():
                out = model.encode(pairs, initial_state=carry, write_mask=mask)
        return out.detach()

    # One warmup per configuration is not timed.
    run()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        y = run()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings), y


def main():
    torch.set_num_threads(1)
    rows = []
    for seed in (13, 29, 47):
        for width, length, gradient in (
            (24, 64, False), (24, 512, False), (24, 2048, False),
            (24, 8192, False), (64, 2048, False), (24, 512, True),
            (24, 2048, True),
        ):
            torch.manual_seed(seed)
            ref = Core(width)
            pairs = torch.randint(256, (4, length, 2))
            mask = torch.rand(4, length) > .1
            carry = torch.randn(4, width, width) * .1
            ref_time, expected = measure(ref, pairs, mask, carry, gradient)
            for block in (16, 32, 64, 128):
                fast = BlockDeltaCore(width, block)
                fast.load_state_dict(ref.state_dict())
                actual_time, got = measure(fast, pairs, mask, carry, gradient)
                row = {
                    "seed": seed, "width": width, "length": length, "batch": 4,
                    "gradient": gradient, "block": block, "serial_seconds": ref_time,
                    "block_seconds": actual_time, "speedup": ref_time / actual_time,
                    "max_state_error": float((expected - got).abs().max()),
                }
                if gradient:
                    errors = [float((p.grad - q.grad).abs().max())
                              for p, q in zip(ref.parameters(), fast.parameters(), strict=True)
                              if p.grad is not None]
                    row["max_parameter_gradient_error"] = max(errors)
                rows.append(row)
                print(json.dumps(row), flush=True)
    here = Path(__file__).parent
    paths = ("src/agi_ai/block_delta.py", "src/agi_ai/state.py", "src/agi_ai/core.py")
    out = {"torch": torch.__version__, "threads": 1, "dtype": "float32",
           "repeats": 3, "source_sha256": {
               p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths
           }, "rows": rows}
    (here / "results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
