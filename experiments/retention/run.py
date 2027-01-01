"""Frozen backbone, two sequential batches. Scores measure byte prediction."""

import json
from itertools import chain
from pathlib import Path

import torch

from agi_ai.retention import ReplayMemory
from agi_ai.train import HybridModel, Router, code


def windows(names):
    _, v, _, y = code(names)
    return [bytes(row) for row in torch.cat((v[:, -8:], y[:, None]), 1).tolist()]


@torch.no_grad()
def run(policies=("frequency", "random", "gain", "diverse"), filename="results.json"):
    torch.set_num_threads(1)
    model, gate = HybridModel(), Router()
    for module, name in [(model, "weights"), (gate, "dynamic_0")]:
        obj = json.loads(Path("experiments/routing", name + ".json").read_text())
        module.load_state_dict({k: torch.tensor(v) for k, v in obj.items()})
    first = windows(["cognition", "composition", "world_model", "numeric_cognition"])
    second = windows(["raw_numeric"])
    probes = {}
    for name, data in [
        ("old", code(["evidence_calibration"])),
        ("related", code(["test_raw_numeric"], Path("tests"))),
        ("other", code(["test_compact", "test_routing"], Path("tests"))),
    ]:
        x, v, _, y = data
        a, b, _ = model.components(x, v)
        probes[name] = (v, y, a, b)

    def evaluate(store):
        scores = {}
        for name, (v, y, a, b) in probes.items():
            p = gate(store.read(v), a, b)
            scores[name] = [
                len(y),
                int((p.argmax(1) == y).sum()),
                float(-p.gather(1, y[:, None]).log2().mean()),
            ]
        return scores

    results = []
    for seed in range(3):
        for policy in policies:
            old = ReplayMemory(first, 4096, policy, seed)
            updated = ReplayMemory(chain(old.replay(), second), 4096, policy, 100 + seed)
            results.append(
                {
                    "seed": seed,
                    "policy": policy,
                    "bytes": len(updated.records),
                    "before": evaluate(old),
                    "after": evaluate(updated),
                }
            )
            print(seed, policy, flush=True)
    Path(__file__).with_name(filename).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
