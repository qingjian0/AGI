"""Compare reward-trained raw action logits and a tied relational query policy."""

import hashlib
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.active_structure import layouts, sample
from agi_ai.sequence_data import SequenceData
from experiments.active_structure.run import INIT, load, outcome, policy
from experiments.unified_sequence.run import evaluate

OUT = Path(__file__).parent
SEEDS = (461, 467)
STEPS = 240
BATCH = 48


def scores(model, episodes, mode, log_scale):
    if mode == "raw":
        return policy(model, episodes)
    if mode == "uniform":
        return torch.zeros(len(episodes), 4)
    # The format contract exposes a goal byte and four slot-key bytes.
    # A shared embedding makes equality a strong architectural prior.
    prompts = [e.prompt() for e in episodes]
    if any(
        len(p) != 24
        or p[:5] != b"goal "
        or p[7:14] != b" slots "
        or p[18:] != b"; ask:"
        for p in prompts
    ):
        raise ValueError("unexpected prompt format")
    ids = torch.tensor([list(p) for p in prompts])
    goal = F.normalize(model.embedding(ids[:, 5]), dim=-1)
    slots = F.normalize(model.embedding(ids[:, 14:18]), dim=-1)
    return F.softplus(log_scale) * (slots * goal[:, None]).sum(-1)


@torch.no_grad()
def assess(model, episodes, mode, log_scale, seed, stochastic=False):
    rng = torch.Generator().manual_seed(seed)
    counts = {
        "n": len(episodes),
        "correct": 0,
        "both": 0,
        "informative": 0,
        "copy": 0,
        "changed": 0,
    }
    actions_count = [0] * 4
    for start in range(0, len(episodes), BATCH):
        rows = episodes[start : start + BATCH]
        logits = scores(model, rows, mode, log_scale)
        actions = (
            torch.multinomial(logits.softmax(-1), 1, generator=rng).flatten()
            if stochastic
            else logits.argmax(-1)
        ).tolist()
        alt = [e.intervene() for e in rows]
        pred = outcome(model, rows, actions).argmax(-1).tolist()
        counter = outcome(model, alt, actions).argmax(-1).tolist()
        for e, a, p, q, act in zip(rows, alt, pred, counter, actions, strict=True):
            counts["correct"] += p == e.answer()
            counts["both"] += p == e.answer() and q == a.answer()
            counts["informative"] += e.keys[act] == e.goal
            counts["copy"] += e.values[act] == e.answer()
            counts["changed"] += p != q
            actions_count[act] += 1
    return {**counts, "actions": actions_count}


def main():
    torch.set_num_threads(1)
    records = []
    for seed in SEEDS:
        data = SequenceData(seed=seed, context=128)
        train_rng = random.Random(10000 + seed)
        train_layouts = layouts("train")
        batches = [
            [sample(train_rng, train_layouts) for _ in range(BATCH)]
            for _ in range(STEPS)
        ]
        code_rng = random.Random(20000 + seed)
        replay = [data.batch("language", batch_size=4, rng=code_rng) for _ in batches]
        held = {
            split: [
                sample(random.Random(seed * 100000 + i), layouts(split))
                for i in range(384)
            ]
            for split in ("held", "novel")
        }
        old = {
            t: data.batch(
                t, split="held", batch_size=32, rng=random.Random(seed + i + 40000)
            )
            for i, t in enumerate(("language", "semantic", "memory", "correction"))
        }
        before = evaluate(load(INIT), old)
        for mode in ("raw", "uniform", "tied"):
            torch.manual_seed(seed)
            model = load(INIT)
            log_scale = torch.nn.Parameter(torch.tensor(4.0))
            params = (
                [*model.parameters(), log_scale]
                if mode == "tied"
                else model.parameters()
            )
            opt = torch.optim.AdamW(params, lr=0.003)
            initial = {
                s: assess(model, rows, mode, log_scale, seed, mode == "uniform")
                for s, rows in held.items()
            }
            for episodes, code in zip(batches, replay, strict=True):
                model.train()
                logits = scores(model, episodes, mode, log_scale)
                dist = torch.distributions.Categorical(logits=logits)
                actions = dist.sample()
                labels = torch.tensor([e.answer() for e in episodes])
                losses = F.cross_entropy(
                    outcome(model, episodes, actions.tolist()), labels, reduction="none"
                )
                if mode != "uniform":
                    reward = -losses.detach().clamp(max=8)
                    action_loss = (
                        -(dist.log_prob(actions) * (reward - reward.mean())).mean()
                        - 0.02 * dist.entropy().mean()
                    )
                else:
                    action_loss = losses.new_zeros(())
                x, y, _ = code
                loss = (
                    losses.mean()
                    + action_loss
                    + 0.35 * F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + ([log_scale] if mode == "tied" else []),
                    1.0,
                )
                opt.step()
            after = {
                s: assess(model, rows, mode, log_scale, seed, mode == "uniform")
                for s, rows in held.items()
            }
            records.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "steps": STEPS,
                    "queries": STEPS * BATCH,
                    "initial": initial,
                    "held": after,
                    "old": evaluate(model, old),
                    "before": before,
                    "scale": float(F.softplus(log_scale).detach())
                    if mode == "tied"
                    else None,
                }
            )
            print(seed, mode, after, flush=True)
            (OUT / "results.json").write_text(
                json.dumps(
                    {
                        "initial_sha256": hashlib.sha256(INIT.read_bytes()).hexdigest(),
                        "torch": torch.__version__,
                        "rows": records,
                    },
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
