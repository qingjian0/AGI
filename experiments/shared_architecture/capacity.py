"""Single trained-seed prefix-length stress, no extra training.

Synthetic keyed histories; generation procedure is disclosed, not evidence
of natural language meaning. All architectures receive identical bytes.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.shared_architecture.run import build


def generate(seed, count=192):
    rng = random.Random(seed)
    cases = {}
    for n in (4, 8, 16):
        for correction in (False, True):
            rows = []
            labels = []
            for _ in range(count):
                keys = rng.sample(list("abcdefghjkmnpqrstuvwxyz"), n)
                vals = [rng.randrange(10) for _ in keys]
                query = rng.randrange(n)
                records = [f"{k}={v}" for k, v in zip(keys, vals, strict=True)]
                if correction:
                    changed = query if rng.randrange(2) else rng.choice(
                        [i for i in range(n) if i != query])
                    distractor = rng.choice([i for i in range(n) if i not in (query, changed)])
                    edits = [changed, distractor]
                    rng.shuffle(edits)
                    for idx in edits:
                        vals[idx] = (vals[idx] + rng.randrange(1, 10)) % 10
                        records.append(f"{keys[idx]}={vals[idx]}")
                rows.append((";".join(records)+f";{keys[query]}?").encode())
                labels.append(ord(str(vals[query])))
            ids = torch.tensor([list(row) for row in rows])
            cases[f"{'correction' if correction else 'recall'}_{n}"] = ids, torch.tensor(labels)
    return cases


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = generate(65973)
    training = json.loads((args.root/"results.json").read_text())
    seed = training["rows"][0]["seed"]
    result = {}
    for mode in ("gru", "delta", "relational"):
        row = next(r for r in training["rows"] if r["seed"] == seed and r["mode"] == mode)
        path = args.root/f"{mode}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["weight_sha256"]
        model = build(mode, training["width"])
        with np.load(path) as weights:
            model.load_state_dict({k: torch.tensor(weights[k]) for k in weights.files})
        model.eval()
        result[mode] = {}
        for key, (ids, y) in cases.items():
            correct = 0
            for x, yy in zip(ids.split(24), y.split(24), strict=True):
                correct += int((model(x)[:, -1].argmax(-1) == yy).sum())
            result[mode][key] = {"correct": correct, "total": len(ids),
                                  "prompt_bytes": ids.size(1), "exact_keyed_oracle": len(ids)}
    report = {"training_seed": seed, "evaluation_seed": 65973, "rows": result,
              "scope": "single seed supplemental synthetic stress; no new training or semantic claim"}
    (args.root/"capacity.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
