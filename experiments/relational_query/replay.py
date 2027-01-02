"""Test retention by replaying old tasks during relational query training."""

import hashlib
import json
import random

import torch
from torch.nn import functional as F

from agi_ai.active_structure import layouts, sample
from agi_ai.sequence_data import SequenceData
from experiments.active_structure.run import INIT, load, outcome
from experiments.relational_query.run import BATCH, OUT, SEEDS, STEPS, assess, scores
from experiments.unified_sequence.run import evaluate, score


def main():
    torch.set_num_threads(1)
    records = []
    tasks = ("semantic", "memory", "correction")
    for seed in SEEDS:
        data = SequenceData(seed=seed, context=128)
        rng = random.Random(10000 + seed)
        train_layouts = layouts("train")
        batches = [
            [sample(rng, train_layouts) for _ in range(BATCH)] for _ in range(STEPS)
        ]
        code_rng = random.Random(20000 + seed)
        replay = [data.batch("language", batch_size=4, rng=code_rng) for _ in batches]
        task_rng = [random.Random(30000 + seed + i) for i in range(3)]
        extra = [
            [
                data.batch(t, batch_size=4, rng=r)
                for t, r in zip(tasks, task_rng, strict=True)
            ]
            for _ in batches
        ]
        split_layouts = {s: layouts(s) for s in ("held", "novel")}
        held = {
            split: [
                sample(random.Random(seed * 100000 + i), split_layouts[split])
                for i in range(384)
            ]
            for split in ("held", "novel")
        }
        old = {
            t: data.batch(
                t, split="held", batch_size=32, rng=random.Random(seed + i + 40000)
            )
            for i, t in enumerate(("language", *tasks))
        }
        before = evaluate(load(INIT), old)
        torch.manual_seed(seed)
        model = load(INIT)
        scale = torch.nn.Parameter(torch.tensor(4.0))
        opt = torch.optim.AdamW([*model.parameters(), scale], lr=0.003)
        for episodes, code, old_batches in zip(batches, replay, extra, strict=True):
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
            x, y, _ = code
            loss = (
                losses.mean()
                + action_loss
                + 0.35 * F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            )
            loss = loss + 0.35 * sum(score(model, batch)[0] for batch in old_batches)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(), scale], 1.0)
            opt.step()
        records.append(
            {
                "seed": seed,
                "steps": STEPS,
                "queries": STEPS * BATCH,
                "extra_old_batches": STEPS * len(tasks),
                "before": before,
                "held": {
                    s: assess(model, rows, "tied", scale, seed)
                    for s, rows in held.items()
                },
                "old": evaluate(model, old),
            }
        )
        (OUT / "replay_results.json").write_text(
            json.dumps(
                {
                    "initial_sha256": hashlib.sha256(INIT.read_bytes()).hexdigest(),
                    "rows": records,
                },
                indent=2,
            )
            + "\n"
        )
        print(seed, records[-1]["held"], flush=True)


if __name__ == "__main__":
    main()
