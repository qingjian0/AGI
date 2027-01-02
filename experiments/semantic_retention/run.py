"""Compare replay weighting and a one-sided gradient projection for semantics."""

import hashlib
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.active_structure import layouts, sample
from agi_ai.sequence_data import SequenceData
from experiments.active_structure.run import INIT, load, outcome
from experiments.relational_query.run import BATCH, SEEDS, STEPS, assess, scores
from experiments.unified_sequence.run import evaluate, score

OUT = Path(__file__).parent
MODES = ("replay", "weighted", "projected")


def combine_gradients(parameters, semantic_loss, other_loss, weight, project):
    """Protect the semantic gradient from conflicting components of other loss."""
    semantic = torch.autograd.grad(semantic_loss, parameters, allow_unused=True)
    other = torch.autograd.grad(other_loss, parameters, allow_unused=True)
    sem = [
        torch.zeros_like(p) if g is None else g
        for p, g in zip(parameters, semantic, strict=True)
    ]
    oth = [
        torch.zeros_like(p) if g is None else g
        for p, g in zip(parameters, other, strict=True)
    ]
    dot = sum((a * b).sum() for a, b in zip(sem, oth, strict=True))
    norm = sum((a * a).sum() for a in sem)
    other_norm = sum((a * a).sum() for a in oth)
    cosine = dot / (norm * other_norm).sqrt().clamp_min(1e-12)
    coefficient = (
        torch.minimum(dot, dot.new_zeros(())) / norm.clamp_min(1e-12)
        if project
        else dot.new_zeros(())
    )
    for p, a, b in zip(parameters, sem, oth, strict=True):
        p.grad = b - coefficient * a + weight * a
    return float(cosine), bool(dot < 0)


def main():
    torch.set_num_threads(1)
    records = []
    tasks = ("semantic", "memory", "correction")
    train_layouts = layouts("train")
    split_layouts = {s: layouts(s) for s in ("held", "novel")}
    for seed in SEEDS:
        data = SequenceData(seed=seed, context=128)
        rng = random.Random(10000 + seed)
        batches = [
            [sample(rng, train_layouts) for _ in range(BATCH)] for _ in range(STEPS)
        ]
        code_rng = random.Random(20000 + seed)
        code = [data.batch("language", batch_size=4, rng=code_rng) for _ in batches]
        task_rng = [random.Random(30000 + seed + i) for i in range(3)]
        extra = [
            [
                data.batch(t, batch_size=4, rng=r)
                for t, r in zip(tasks, task_rng, strict=True)
            ]
            for _ in batches
        ]
        held = {
            s: [
                sample(random.Random(seed * 100000 + i), split_layouts[s])
                for i in range(384)
            ]
            for s in split_layouts
        }
        old = {
            t: data.batch(
                t, split="held", batch_size=32, rng=random.Random(seed + i + 40000)
            )
            for i, t in enumerate(("language", *tasks))
        }
        before = evaluate(load(INIT), old)
        for mode in MODES:
            torch.manual_seed(seed)
            model = load(INIT)
            scale = torch.nn.Parameter(torch.tensor(4.0))
            params = [*model.parameters(), scale]
            opt = torch.optim.AdamW(params, lr=0.003)
            conflicts = 0
            cosines = []
            for episodes, lang, old_batches in zip(batches, code, extra, strict=True):
                dist = torch.distributions.Categorical(
                    logits=scores(model, episodes, "tied", scale)
                )
                actions = dist.sample()
                labels = torch.tensor([e.answer() for e in episodes])
                losses = F.cross_entropy(
                    outcome(model, episodes, actions.tolist()), labels, reduction="none"
                )
                reward = -losses.detach().clamp(max=8)
                action_loss = (
                    -(dist.log_prob(actions) * (reward - reward.mean())).mean()
                    - 0.02 * dist.entropy().mean()
                )
                x, y, _ = lang
                sem = score(model, old_batches[0])[0]
                other = (
                    losses.mean()
                    + action_loss
                    + 0.35 * F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                )
                other = other + 0.35 * sum(score(model, b)[0] for b in old_batches[1:])
                opt.zero_grad(set_to_none=True)
                cosine, conflict = combine_gradients(
                    params,
                    sem,
                    other,
                    1.4 if mode == "weighted" else 0.35,
                    mode == "projected",
                )
                conflicts += conflict
                cosines.append(cosine)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            row = {
                "seed": seed,
                "mode": mode,
                "steps": STEPS,
                "queries": STEPS * BATCH,
                "conflicts": conflicts,
                "mean_cosine": sum(cosines) / len(cosines),
                "before": before,
                "old": evaluate(model, old),
                "held": {
                    s: assess(model, rows, "tied", scale, seed)
                    for s, rows in held.items()
                },
            }
            records.append(row)
            print(
                seed,
                mode,
                {k: round(v["bpb"], 3) for k, v in row["old"].items()},
                flush=True,
            )
            (OUT / "results.json").write_text(
                json.dumps(
                    {
                        "rows": records,
                        "initial": "experiments/unified_sequence/delta_joint.npz",
                        "initial_sha256": hashlib.sha256(INIT.read_bytes()).hexdigest(),
                        "torch": torch.__version__,
                        "projection": "one-sided, global dot product before gradient clipping",
                        "scope": "same initialization and data streams within each seed",
                    },
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
