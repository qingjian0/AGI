"""Replay seed zero. Memory sizes exclude transient batches and model weights."""

import json
import sys
import time
from pathlib import Path

import torch

from agi_ai.compact import CompactMemory
from agi_ai.offset_memory import OffsetMemory
from agi_ai.train import HybridModel, Router, SuffixMemory, code


def size(obj, seen):
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    total = sys.getsizeof(obj)
    if isinstance(obj, dict):
        total += sum(size(k, seen) + size(v, seen) for k, v in obj.items())
    elif isinstance(obj, SuffixMemory):
        total += size(vars(obj), seen)
    return total


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    model = HybridModel()
    gate = Router()
    for module, name in [(model, "weights"), (gate, "dynamic_0")]:
        params = json.loads(Path("experiments/routing", name + ".json").read_text())
        module.load_state_dict({k: torch.tensor(v) for k, v in params.items()})
    _, v, _, y = code(["cognition", "composition", "world_model", "numeric_cognition"])
    windows = [bytes(row) for row in torch.cat((v[:, -8:], y[:, None]), 1).tolist()]
    base = SuffixMemory(windows)
    compact = CompactMemory(windows)
    offset = OffsetMemory(windows)
    report = {
        "python": sys.version,
        "windows": len(windows),
        "keys": len(base.counts),
        "bytes": [size(m, set()) for m in (base, compact, offset)],
        "splits": {},
    }
    for label, data in [
        ("code", code(["evidence_calibration"])),
        (
            "tests",
            code(
                [
                    "test_" + s
                    for s in (
                        "cognition",
                        "composition",
                        "world_model",
                        "numeric_cognition",
                        "evidence_calibration",
                    )
                ],
                Path("tests"),
            ),
        ),
        ("init", code(["__init__"])),
        ("raw", code(["raw_numeric"])),
        ("raw_tests", code(["test_raw_numeric"], Path("tests"))),
    ]:
        x, v, _, y = data
        local, gen, _ = model.components(x, v)
        a = base.read(v)
        scores = {}
        for threshold in [1, 2, 4, 8]:
            offset = OffsetMemory(windows, threshold)
            start = time.perf_counter()
            b = offset.read(v)
            elapsed = time.perf_counter() - start
            if threshold == 1:
                assert torch.equal(a, b)
            p = gate(b, local, gen)
            scores[threshold] = {
                "read_seconds": elapsed,
                "bytes": size(offset, set()),
                "entries": len(offset),
                "correct": int((p.argmax(1) == y).sum()),
                "bpb": float(-p.gather(1, y[:, None]).clamp_min(1e-12).log2().mean()),
            }
        report["splits"][label] = {"n": len(y), "scores": scores}
    Path(__file__).with_name("pruned.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
