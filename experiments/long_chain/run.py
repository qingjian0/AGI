"""Study long-chain graph inference and forgetting after graph adaptation."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from agi_ai.auto_writer import AutoWriter
from agi_ai.core import graph, rules
from experiments.partitioned_core.run import evaluate


def load_model(checkpoint):
    model = AutoWriter(24)
    model.load_state_dict({k: torch.tensor(v) for k, v in json.loads(
        Path(checkpoint).read_text()).items()})
    return model


def soft_logits(model, state, query_vector):
    e = F.normalize(model.embedding.weight, dim=-1)
    return 12 * query_vector.unsqueeze(1).bmm(state).squeeze(1) @ e[:128].T


def graph_loss(model, item, rollout):
    edges, nodes, kind = item
    length = nodes.size(1) - 1
    batch = len(nodes)
    state = model.encode(edges)
    e = F.normalize(model.embedding.weight, dim=-1)
    offset = 128 * kind
    if rollout:
        h = e[nodes[:, 0] + offset]
        typed = e[torch.arange(128)[None, :] + offset[:, None]]
        losses = []
        for pos in range(length + 1):
            logits = soft_logits(model, state, h)
            current = nodes[:, pos]
            target = nodes[:, min(pos + 1, length)]
            stop = model.stop(logits.gather(1, current[:, None])).flatten()
            losses.append(F.cross_entropy(logits, target) + F.binary_cross_entropy_with_logits(
                stop, torch.full_like(stop, float(pos == length))))
            h = (logits.softmax(-1).unsqueeze(1).bmm(typed)).squeeze(1)
        return torch.stack(losses).mean()
    pos = torch.randint(length + 1, (batch,))
    b = torch.arange(batch)
    current = nodes[b, pos]
    target = nodes[b, (pos + 1).clamp_max(length)]
    logits, stop = model.edge(state, current, kind)
    return F.cross_entropy(logits, target) + F.binary_cross_entropy_with_logits(
        stop, (pos == length).float())


def records(seed, steps, batch):
    torch.manual_seed(30000 + seed)
    depths = [3, 6, 12] * ((steps + 2) // 3)
    depths = [depths[i] for i in torch.randperm(len(depths)).tolist()][:steps]
    mixed = [graph(batch, d) for d in depths]
    short = [graph(batch, 3) for _ in depths]
    raw = torch.tensor(list(Path("src/agi_ai/state.py").read_bytes()))
    replay = []
    for _ in depths:
        w = raw.unfold(0, 11, 1)[torch.randint(len(raw) - 10, (batch,))]
        replay.append((w, rules(batch)))
    return mixed, short, replay, depths


def adapt(model, mode, data, seed, lr):
    mixed, short, replay, _depths = data
    torch.manual_seed(40000 + seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    counts = {"graph_hops": 0, "replay_examples": 0}
    for i in range(len(mixed)):
        optimizer.zero_grad(set_to_none=True)
        item = short[i] if mode == "short" else mixed[i]
        rollout = mode in ("rollout", "replay")
        objective = graph_loss(model, item, rollout)
        counts["graph_hops"] += len(item[0]) * (item[1].size(1) if rollout else 1)
        if mode == "replay":
            w, (pairs, q, y) = replay[i]
            objective = objective + F.cross_entropy(model.language(w[:, :-1]), w[:, -1])
            objective = objective + F.cross_entropy(model.infer(pairs, q), y)
            counts["replay_examples"] += len(w) * 2
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return counts


@torch.no_grad()
def exact_check(edges, nodes, kind):
    keys = nodes[:, :-1] + 128 * kind[:, None]
    keys = torch.cat([keys, nodes[:, -1:] + 128 * kind[:, None]], 1)
    matches = keys[:, :, None] == edges[:, None, :, 0]
    assert (matches.sum(-1) == 1).all()
    targets = (matches.long() * edges[:, None, :, 1]).sum(-1)
    assert torch.equal(targets[:, :-1], nodes[:, 1:])
    assert torch.equal(targets[:, -1], nodes[:, -1])


@torch.no_grad()
def panel(model, seed, n):
    torch.manual_seed(90000 + seed)
    rows = {}
    e = F.normalize(model.embedding.weight, dim=-1)
    for length in (3, 6, 12, 24):
        edges, nodes, kind = graph(n, length)
        exact_check(edges, nodes, kind)
        state = model.encode(edges)
        torch.arange(n)
        current = nodes[:, 0]
        exact_path = torch.ones(n, dtype=torch.bool)
        for step in range(length):
            logits, _ = model.edge(state, current, kind)
            current = logits.argmax(-1)
            exact_path &= current == nodes[:, step + 1]
        endpoint = current == nodes[:, -1]
        teacher_correct = 0
        stop_correct = 0
        for pos in range(length + 1):
            logits, stop = model.edge(state, nodes[:, pos], kind)
            target = nodes[:, min(pos + 1, length)]
            teacher_correct += int((logits.argmax(-1) == target).sum())
            stop_correct += int(((stop > 0) == (pos == length)).sum())
        typed = e[torch.arange(128)[None, :] + 128 * kind[:, None]]
        h = e[nodes[:, 0] + 128 * kind]
        for _ in range(length):
            probabilities = soft_logits(model, state, h).softmax(-1)
            h = probabilities.unsqueeze(1).bmm(typed).squeeze(1)
        soft_end = probabilities.argmax(-1) == nodes[:, -1]
        current = nodes[:, 0]
        stopped = torch.full_like(current, -1)
        for step in range(length + 3):
            logits, halt = model.edge(state, current, kind)
            stopped = torch.where((stopped < 0) & (halt > 0), step, stopped)
            current = torch.where(stopped < 0, logits.argmax(-1), current)
        rows[str(length)] = {
            "n": n, "teacher_correct": teacher_correct,
            "teacher_total": n * (length + 1), "stop_correct": stop_correct,
            "endpoint": int(endpoint.sum()), "path": int(exact_path.sum()),
            "soft_endpoint": int(soft_end.sum()),
            "stop_aware": int(((current == nodes[:, -1]) & (stopped == length)).sum()),
            "exact_table": n,
        }
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/auto_writer/weights/auto.json")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-n", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--output", default="experiments/long_chain/results.json")
    parser.add_argument("--weights-dir")
    args = parser.parse_args()
    if min(args.seeds, args.steps, args.batch, args.eval_n, args.lr) <= 0:
        parser.error("positive settings required")
    torch.set_num_threads(1)
    start = perf_counter()
    rows = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        data = records(seed, args.steps, args.batch)
        for mode in ("frozen", "short", "mixed", "rollout", "replay"):
            model = load_model(args.checkpoint)
            counts = {} if mode == "frozen" else adapt(model, mode, data, seed, args.lr)
            model.eval()
            row = {"seed": seed, "mode": mode, "counts": counts,
                   "chain": panel(model, seed, args.eval_n),
                   "other_tasks": evaluate(model, seed)}
            if seed == args.seed_start and mode == "replay" and args.weights_dir:
                out = Path(args.weights_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "replay.json").write_text(json.dumps(
                    {k: v.tolist() for k, v in model.state_dict().items()},
                    separators=(",", ":")) + "\n")
            rows.append(row)
            print(json.dumps(row), flush=True)
    paths = ("src/agi_ai/core.py", "src/agi_ai/state.py", "src/agi_ai/auto_writer.py",
             "src/agi_ai/writer_core.py", "src/agi_ai/capacity.py")
    result = {"config": vars(args), "torch": torch.__version__, "rows": rows,
              "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
              "source_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
              "seconds": perf_counter() - start}
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
