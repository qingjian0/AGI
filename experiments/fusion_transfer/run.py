"""Frozen three-expert comparison with document-balanced calibration and anchor ablation."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import torch

from agi_ai.routing import Router
from agi_ai.train import batch, code, evidence, memory, predict, world
from agi_ai.unified import HybridModel, SuffixMemory, UnifiedModel

TRAIN = ["cognition", "composition", "world_model", "numeric_cognition"]
CAL = ["tests/test_unified.py", "tests/test_silent_inversion.py", "src/agi_ai/compact.py"]
TEST = [
    "src/agi_ai/core.py",
    "src/agi_ai/state.py",
    "src/agi_ai/retention.py",
    "tests/test_core.py",
]
OLD = ["src/agi_ai/evidence_calibration.py"]
ANCHOR = torch.tensor([0.75, 0.125, 0.125])
DATA_HEAD = "9e62542acad41233694bab2e78849e8f4924d5f6"


def dataset(path):
    p = Path(path)
    return code([p.stem], p.parent)


def fit_backbone(seed, data):
    torch.manual_seed(seed)
    UnifiedModel(16)
    rng = torch.get_rng_state()
    torch.manual_seed(seed)
    model = HybridModel(16)
    torch.set_rng_state(rng)
    opt = torch.optim.Adam(model.parameters(), lr=0.025)
    for _ in range(160):
        losses = []
        for rows in (memory(64), world(16), evidence(64), batch(data, 64)):
            p, y = predict(model, rows)
            losses.append(-p.gather(1, y[:, None]).clamp_min(1e-9).log().mean())
        opt.zero_grad()
        sum(losses).backward()
        opt.step()
    return model.eval()


def targets(p, y):
    return p.gather(2, y[:, None, None].expand(-1, 3, 1)).squeeze(-1)


def fit_constant(mass, scale, steps=100):
    # EM for convex maximum likelihood on the simplex, no learned features.
    w = ANCHOR.clone()
    for _ in range(steps):
        responsibilities = mass * w
        responsibilities /= responsibilities.sum(1, keepdim=True).clamp_min(1e-12)
        w = (responsibilities * scale[:, None]).sum(0)
    return w / w.sum()


def fit_router(p, y, scale, anchor_fraction, steps=100):
    router = Router(True)
    x = router.features(p)
    mass = targets(p, y)
    opt = torch.optim.Adam(router.parameters(), lr=0.04)
    for _ in range(steps):
        w = anchor_fraction * ANCHOR + (1 - anchor_fraction) * router.linear(x).softmax(1)
        loss = -(scale * (w * mass).sum(1).clamp_min(1e-12).log()).sum()
        loss = loss + 0.001 * router.linear.weight.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return router


@torch.no_grad()
def metrics(p, y, w):
    q = (p * w.unsqueeze(-1)).sum(1)
    return {
        "n": len(y),
        "hits": int((q.argmax(1) == y).sum()),
        "bpb": float(-q.gather(1, y[:, None]).clamp_min(1e-12).log2().mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("experiments/fusion_transfer"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    data_dir = tempfile.TemporaryDirectory()
    root = Path(data_dir.name)
    files = [f"src/agi_ai/{x}.py" for x in TRAIN] + CAL + TEST + OLD
    for path in files:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["git", "show", DATA_HEAD + ":" + path]))
    training = code(TRAIN, root / "src/agi_ai")
    store = SuffixMemory(
        bytes(row) for row in torch.cat((training[1][:, -8:], training[3][:, None]), 1).tolist()
    )
    files = [f"src/agi_ai/{x}.py" for x in TRAIN] + CAL + TEST + OLD
    assert len(set(files)) == len(files)
    panels = {}
    for path in CAL + TEST + OLD:
        x, v, _, y = dataset(root / path)
        panels[path] = (x, v, y, store.read(v))
    rows = []
    weights = {}
    for seed in range(args.seeds):
        model = fit_backbone(seed, training)
        ps = {}
        with torch.no_grad():
            for path, (x, v, y, prior) in panels.items():
                local, gen, _ = model.components(x, v)
                ps[path] = (torch.stack([prior, local, gen], 1), y)
        p = torch.cat([ps[path][0] for path in CAL])
        y = torch.cat([ps[path][1] for path in CAL])
        scale = torch.cat(
            [torch.full((len(ps[path][1]),), 1 / (len(CAL) * len(ps[path][1]))) for path in CAL]
        )
        constant = fit_constant(targets(p, y), scale)
        routers = {
            name: fit_router(p, y, scale, frac)
            for name, frac in [("dynamic", 0.0), ("anchored", 0.5)]
        }
        if seed == 0:
            weights = {
                name: {k: v.tolist() for k, v in model_.state_dict().items()}
                for name, model_ in routers.items()
            }
            weights["constant"] = constant.tolist()
        with torch.no_grad():
            for path, (panel, label) in ps.items():
                methods = {"original": ANCHOR, "constant": constant}
                for name, frac in [("dynamic", 0.0), ("anchored", 0.5)]:
                    router = routers[name]
                    methods[name] = frac * ANCHOR + (1 - frac) * router.linear(
                        router.features(panel)
                    ).softmax(1)
                rows.append(
                    dict(
                        seed=seed,
                        document=path,
                        split="cal" if path in CAL else "fresh" if path in TEST else "historic",
                        **{name: metrics(panel, label, w) for name, w in methods.items()},
                    )
                )
    report = {
        "train": TRAIN,
        "calibration": CAL,
        "test": TEST,
        "historic": OLD,
        "seed_count": args.seeds,
        "torch": torch.__version__,
        "backbone_parameters": 26098,
        "gate_parameters": 39,
        "constant_parameters": 3,
        "gate_updates": 100,
        "backbone_updates_per_seed": 160,
        "suffix_entries": len(store.counts),
        "suffix_count_cells": sum(len(v) for v in store.counts.values()),
        "suffix_payload_bytes": sum(len(k) + 5 * len(v) + 1 for k, v in store.counts.items()),
        "file_sha256": {
            path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in files
        },
        "rows": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "router_weights_seed0.json").write_text(json.dumps(weights, indent=2) + "\n")
    data_dir.cleanup()


if __name__ == "__main__":
    main()
