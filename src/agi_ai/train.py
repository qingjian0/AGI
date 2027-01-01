"""Run from repository root with python -m agi_ai.train --device cpu."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from agi_ai.evidence_calibration import EvidenceCalibration
from agi_ai.routing import Router
from agi_ai.unified import HybridModel, SuffixMemory, UnifiedModel


def memory(n):
    keys = torch.randint(4, (n, 24))
    values = torch.randint(8, keys.shape)
    query = keys[torch.arange(n), torch.randint(24, (n,))]
    match = keys == query[:, None]
    x = torch.zeros(n, 24, 5)
    x[:, :, 0] = match
    x[:, :, 1] = torch.linspace(1, 0, 24)
    x[:, :, 4] = 1
    index = (match * torch.arange(24)).max(1).values
    return x, values, 8, values[torch.arange(n), index]


def world(n):
    before = torch.randint(2, (n, 16, 6))
    route = torch.rand(n, 6).argsort(1)
    after = before.gather(2, route[:, None, :].expand_as(before))
    state = torch.randint(2, (n, 6))
    x = torch.zeros(n, 6, 6, 5)
    x[..., 0] = (after[:, :, :, None] == before[:, :, None, :]).float().mean(1)
    return (
        x.reshape(-1, 6, 5),
        state[:, None, :].expand(-1, 6, -1).reshape(-1, 6),
        2,
        state.gather(1, route).flatten(),
    )


def evidence(n, shift=False):
    # First three channels share a source. Verified independent calibration split.
    def draw(size):
        ok = torch.rand(size, 3) < 0.8
        if shift:
            ok[:, 0] = ~ok[:, 0]
        return ok[:, [0, 0, 0, 1, 2]]

    calibration = draw(256)
    y = torch.randint(2, (n,))
    v = torch.where(draw(n), y[:, None], 1 - y[:, None])
    x = torch.zeros(n, 5, 5)
    x[:, :, 2] = (calibration[:, :, None] == calibration[:, None, :]).all(0).float().mean(1)
    x[:, :, 3] = calibration.float().mean(0)
    return x, v, 2, y, calibration


def code(files, root=Path("src/agi_ai")):
    rows = []
    for file in files:
        data = torch.tensor(list((root / (file + ".py")).read_bytes()))
        windows = data.unfold(0, 69, 1)
        contexts = windows.unfold(1, 5, 1)
        x = torch.zeros(len(windows), 64, 5)
        matches = contexts[:, :64, :4] == contexts[:, 64:, :4]
        x[:, :, 0] = matches.flip(2).cumprod(2).sum(2) / 4
        x[:, :, 1] = torch.linspace(1, 0, 64)
        rows.append((x, contexts[:, :64, 4], windows[:, -1]))
    a, b, c = [torch.cat(parts) for parts in zip(*rows)]
    return a, b, 256, c


def batch(data, n):
    x, v, k, y = data[:4]
    i = torch.randint(len(y), (n,))
    return x[i], v[i], k, y[i]


def predict(model, data, fixed=False):
    x, v, k, y = data[:4]
    device = next(model.parameters()).device
    return model(x.to(device), v.to(device), k, fixed), y.to(device)


@torch.no_grad()
def rollout(model):
    scores = []
    for _ in range(32):
        d = 12
        actions = []
        for _ in range(3):
            route = torch.randperm(d)
            before = torch.randint(2, (20, d))
            actions.append((before, before[:, route], route))
        true = state = torch.randint(2, (d,))
        row = []
        for step in range(32):
            a, b, r = actions[int(torch.randint(3, ()))]
            state = model.transition(a, b, state).argmax(1)
            true = true[r]
            if step in (0, 7, 31):
                row.append(float(torch.equal(true, state)))
        scores.append(row)
    return torch.tensor(scores).mean(0).tolist()


def run(seed, steps, width, device, train, test, output, hybrid=False, banks=None):
    torch.manual_seed(seed)
    factory = HybridModel if hybrid else UnifiedModel
    if hybrid:
        UnifiedModel(width)
        paired_rng = torch.get_rng_state()
        torch.manual_seed(seed)
    model = factory(width).to(device)
    if hybrid:
        torch.set_rng_state(paired_rng)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025)

    start = perf_counter()
    for _ in range(steps):
        losses = []
        for data in (memory(64), world(16), evidence(64), batch(train, 64)):
            p, y = predict(model, data)
            # Uncopyable bytes have no support. Evaluate them as misses.
            mass = p.gather(1, y[:, None])
            losses.append(-mass.clamp_min(1e-9).log().mean())
        optimizer.zero_grad()
        sum(losses).backward()
        optimizer.step()
    model.cpu().eval()
    result = {
        "seed": seed,
        "params": sum(p.numel() for p in model.parameters()),
        "seconds": perf_counter() - start,
    }
    routers = {}
    if banks and "calibration" in banks:
        (cx, cv, _, cy), cp = banks["calibration"]
        with torch.no_grad():
            cl, cg, _ = model.components(cx, cv)
        for key in ("constant", "dynamic"):
            router = Router(key == "dynamic").fit(cp, cl, cg, cy)
            routers[key] = router
            (output / f"{key}_{seed}.json").write_text(
                json.dumps({k: v.tolist() for k, v in router.state_dict().items()})
            )
    torch.manual_seed(190000 + seed)
    with torch.no_grad():
        for name, data in zip(
            ("memory", "transition", "code", "normal", "shift"),
            (memory(1024), world(256), test, evidence(2048), evidence(2048, True)),
        ):
            metrics = {}
            for fixed in (True, False):
                p, y = predict(model, data, fixed)
                conf, guess = p.max(1)
                metrics["fixed" if fixed else "trained"] = (guess == y).float().mean().item()
            metrics["wrong_confident"] = ((guess != y) & (conf >= 0.9)).float().mean().item()
            metrics["coverage90"] = (conf >= 0.9).float().mean().item()
            if name == "code" and banks:
                result["long_memory"] = {}
                for label, (dataset, prior) in banks.items():
                    if label == "calibration":
                        continue
                    xx, vv, _, yy = dataset
                    local, gen, _ = model.components(xx, vv)
                    result["long_memory"][label] = {"n": len(yy)}
                    for method, dist in (
                        ("suffix", prior),
                        ("local", local),
                        ("equal", (local + gen) / 2),
                        ("fusion", model.fuse(prior, local, gen)),
                    ):
                        result["long_memory"][label][method] = int((dist.argmax(1) == yy).sum())
                    if routers:
                        row = result["long_memory"][label]
                        for key, fn in {"fusion": model.fuse, **routers}.items():
                            q = fn(prior, local, gen)
                            row[key] = int((q.argmax(1) == yy).sum())
                            row[key + "_bpb"] = float(
                                -q.gather(1, yy[:, None]).clamp_min(1e-12).log2().mean()
                            )
            if name == "code" and hybrid:
                result["code_breakdown"] = breakdown(model, data)
                result["transfer_tests"] = breakdown(
                    model,
                    code(
                        [
                            "test_cognition",
                            "test_composition",
                            "test_world_model",
                            "test_numeric_cognition",
                            "test_evidence_calibration",
                        ],
                        Path("tests"),
                    ),
                )
            if name in ("normal", "shift"):
                cal = EvidenceCalibration.fit(tuple("abcde"), tuple(map(tuple, data[4].tolist())))
                probs = torch.tensor([cal.posterior(tuple(row)) for row in data[1].bool().tolist()])
                metrics["joint_calibration"] = ((probs > 0.5) == y).float().mean().item()
                # Compare stale and fresh verified channel histories on identical votes.
                stale = data[0].clone()
                stale[:, :, 3] = 0.8
                for label, prob in (
                    ("stale", model(stale, data[1], 2)),
                    ("reoriented", model.calibrated_votes(data[0], data[1])),
                ):
                    score, answers = prob.max(1)
                    metrics[label] = (answers == y).float().mean().item()
                    metrics[label + "_wrong90"] = (
                        ((answers != y) & (score >= 0.9)).float().mean().item()
                    )
                    metrics[label + "_coverage90"] = (score >= 0.9).float().mean().item()
            if name == "memory":
                x, v, k, _ = data
                masked = x.clone()
                masked[:, :, 1] = 0
                metrics["without_age"] = (model(masked, v, k).argmax(1) == y).float().mean().item()
                metrics["last_match"] = (
                    (v[torch.arange(len(y)), 23 - x[:, :, 0].flip(1).argmax(1)] == y)
                    .float()
                    .mean()
                    .item()
                )
            result[name] = metrics
        result["depth_1_8_32"] = rollout(model)
    if seed == 0:
        path = output / "weights.json"
        path.write_text(json.dumps({k: v.tolist() for k, v in model.state_dict().items()}))
        copy = factory(width)
        copy.load_state_dict({k: torch.tensor(v) for k, v in json.loads(path.read_text()).items()})
        assert torch.equal(predict(copy, test)[0], predict(model, test)[0])
    return result


def breakdown(model, data):
    x, v, _, y = data
    local, generated, gate = model.components(x, v)
    hit = (v == y[:, None]).any(1)
    result = {"n": len(y), "copyable": int(hit.sum())}
    for label, p in [
        ("local", local),
        ("generated", generated),
        ("equal", (local + generated) / 2),
        ("hybrid", torch.lerp(local, generated, gate)),
    ]:
        right = p.argmax(1) == y
        result[label] = [int(right.sum()), int(right[~hit].sum())]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--routing", action="store_true")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--compact", action="store_true")
    storage.add_argument("--offset-support", type=int, help="minimum suffix count (1 is exact)")
    storage.add_argument("--replay-budget", type=int)
    parser.add_argument(
        "--retention", choices=["gain", "random", "frequency", "diverse"], default="diverse"
    )
    relation = parser.add_mutually_exclusive_group()
    relation.add_argument("--relation-state", action="store_true")
    relation.add_argument("--capacity", action="store_true")
    relation.add_argument("--core", action="store_true")
    args = parser.parse_args()
    if args.relation_state or args.capacity or args.core:
        if args.core:
            from agi_ai.core import benchmark

            args.output = args.output or Path("experiments/core")
        elif args.capacity:
            from agi_ai.capacity import benchmark

            args.output = args.output or Path("experiments/capacity")
        else:
            from agi_ai.state import benchmark

        if (
            args.hybrid
            or args.routing
            or args.compact
            or args.offset_support is not None
            or args.replay_budget is not None
        ):
            parser.error("relation state uses its own memory")
        if min(args.steps, args.seeds, args.width) < 1:
            parser.error("positive budgets required")
        args.output = args.output or Path("experiments/relation_state")
        return benchmark(args)
    if args.replay_budget is not None:
        if args.replay_budget < 1:
            parser.error("positive replay budget required")
        args.hybrid = True
        args.output = args.output or Path(
            f"experiments/replay_{args.retention}_{args.replay_budget}"
        )
    if args.offset_support is not None:
        if args.offset_support < 1:
            parser.error("minimum support must be positive")
        args.hybrid = True
        args.output = args.output or Path(f"experiments/offset_run_{args.offset_support}")
    if args.compact:
        args.hybrid = True
        args.output = args.output or Path("experiments/compact_run")
    if args.routing:
        args.hybrid = True
        args.output = args.output or Path("experiments/routing")
    if args.output is None:
        args.output = Path("experiments/hybrid" if args.hybrid else "experiments/unified")
    if min(args.steps, args.width, args.seeds) < 1:
        parser.error("positive budgets required")
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    train = code(["cognition", "composition", "world_model", "numeric_cognition"])
    test = code(["evidence_calibration"])
    banks = {}
    if args.hybrid:
        from functools import partial

        from agi_ai.compact import CompactMemory
        from agi_ai.offset_memory import OffsetMemory

        factory = CompactMemory if args.compact else SuffixMemory
        if args.offset_support:
            factory = partial(OffsetMemory, min_support=args.offset_support)
        if args.replay_budget:
            from agi_ai.retention import ReplayMemory

            factory = partial(ReplayMemory, budget=args.replay_budget, policy=args.retention)
        store = factory(
            bytes(row) for row in torch.cat((train[1][:, -8:], train[3][:, None]), 1).tolist()
        )
        transfer = code(
            [
                "test_cognition",
                "test_composition",
                "test_world_model",
                "test_numeric_cognition",
                "test_evidence_calibration",
            ],
            Path("tests"),
        )
        for label, data in (("code", test), ("tests", transfer), ("init", code(["__init__"]))):
            banks[label] = (data, store.read(data[1]))
        if args.routing:
            for label, data in [
                ("calibration", code(["test_unified", "test_silent_inversion"], Path("tests"))),
                ("raw", code(["raw_numeric"])),
                ("raw_tests", code(["test_raw_numeric"], Path("tests"))),
            ]:
                banks[label] = (data, store.read(data[1]))
    runs = [
        run(i, args.steps, args.width, args.device, train, test, args.output, args.hybrid, banks)
        for i in range(args.seeds)
    ]
    report = {
        "config": vars(args),
        "torch": torch.__version__,
        "train": len(train[3]),
        "test": len(test[3]),
        "runs": runs,
    }
    (args.output / "results.json").write_text(json.dumps(report, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
