"""Matched shared-state imagination training on real code and interventions."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.behavior_learning import HELD, evaluation_panel, panel_digest, source_manifest
from agi_ai.latent_dynamics import encode_interventions, imagined_rollout, intervention_pair
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.behavior_learning.run import evaluate as evaluate_behavior
from experiments.unified_sequence.run import TASKS, evaluate

MODES = ("nll", "imagined", "shuffled")


def make_panel(rng, count, depth, alphabet, forbidden=()):
    pairs = []
    seen = set(forbidden)
    while len(pairs) < count:
        pair = intervention_pair(rng, depth=depth, alphabet=alphabet)
        if any(case.prompt in seen for case in pair):
            continue
        seen.update(case.prompt for case in pair)
        pairs.append(pair)
    return pairs, seen


def task_loss(model, b):
    x, y, mask = b
    width = int(mask.nonzero()[:, 1].max()) + 1
    x, y, mask = x[:, :width], y[:, :width], mask[:, :width]
    return F.cross_entropy(model(x)[mask], y[mask])


@torch.no_grad()
def score_interventions(model, pairs):
    flat = [case for pair in pairs for case in pair]
    x, y = encode_interventions(flat)
    guesses = []
    ce = 0.
    for i in range(0, len(y), 32):
        logits = model(x[i:i+32])[:, -1]
        guesses.extend(logits.argmax(-1).tolist())
        ce += float(F.cross_entropy(logits, y[i:i+32], reduction="sum"))
    correct = [p == q for p, q in zip(guesses, y.tolist(), strict=True)]
    # A deterministic order-blind model must assign the same answer to both
    # members of each pair, thus paired exact is provably bounded by zero.
    return {"n": len(y), "pairs": len(pairs), "free_exact": sum(correct),
            "paired_exact": sum(a and b for a, b in zip(correct[::2], correct[1::2], strict=True)),
            "bpb": ce / len(y) / math.log(2), "order_blind_paired_upper_bound": 0,
            "outputs": guesses, "answers": y.tolist()}


@torch.no_grad()
def forecast_score(model, x, anchor, horizon):
    actual, _, imagined = imagined_rollout(model, x[:, :anchor], x[:, anchor:anchor+horizon])
    wrong, _, _ = imagined_rollout(model, x[:, :anchor], x[:, anchor:anchor+horizon], shuffled=True)
    _, truth = model.advance(x[:, :anchor+horizon])
    h = truth.recurrent[0]
    c = truth.context.flatten(1)
    return {"true_distances": actual.tolist(), "shuffled_distances": wrong.tolist(),
            "teacher_hidden_between_row_variance": float(h.var(dim=0, unbiased=False).mean()),
            "teacher_context_between_row_variance": float(c.var(dim=0, unbiased=False).mean()),
            "imagined_hidden_between_row_variance": float(imagined.recurrent[0].var(dim=0, unbiased=False).mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=90)
    p.add_argument("--seeds", type=int, nargs="+", default=[307, 311, 313])
    p.add_argument("--weight", type=float, default=.5)
    p.add_argument("--contrastive", action="store_true",
                   help="Only add the targeted anti-shrinkage margin arm.")
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    held_behavior, _ = evaluation_panel(HELD, 7061, 4)
    rows = []
    for seed in args.seeds:
        data = SequenceData(seed=seed, context=96)
        held = {t: data.batch(t, "held", 64, random.Random(90000+seed+i))
                for i, t in enumerate(TASKS)}
        # Separate initial-state/source/action settings; paired prompts never
        # appear in training. New names are held only in the extrapolation split.
        seen, excluded = make_panel(random.Random(seed+23000), 32, 4, "abcd")
        long, excluded = make_panel(random.Random(seed+24000), 32, 8, "abcd", excluded)
        new_names, excluded = make_panel(random.Random(seed+25000), 32, 8, "uvwx", excluded)
        panels = {"seen_depth": seen, "longer": long, "longer_new_names": new_names}
        rngs = [random.Random(12000+seed+i) for i in range(len(TASKS))]
        ri = random.Random(26000+seed)
        batches = []
        for _ in range(args.steps):
            d = {t: data.batch(t, "train", 4, rngs[i]) for i, t in enumerate(TASKS)}
            iv = []
            for _ in range(2):
                while True:
                    pair = intervention_pair(ri, depth=4)
                    if all(c.prompt not in excluded for c in pair):
                        iv.extend(pair)
                        break
            d["intervention"] = encode_interventions(iv)
            # Forecast anchors are sampled independently of the model/answers.
            anchor = ri.randrange(16, 80-args.horizon)
            ia = ri.randrange(8, d["intervention"][0].shape[1]-args.horizon)
            batches.append((d, anchor, ia))
        for mode in (("contrastive",) if args.contrastive else MODES):
            torch.manual_seed(seed)
            model = UnifiedSequence(width=32, memory=True)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            counts = dict.fromkeys((*TASKS, "intervention"), 0)
            curve = []
            started = perf_counter()
            forecast_states = 0
            for i, (d, anchor, ia) in enumerate(batches, 1):
                opt.zero_grad(set_to_none=True)
                ll = []
                for t in TASKS:
                    ll.append(task_loss(model, d[t]))
                    counts[t] += int(d[t][2].sum())
                x, y = d["intervention"]
                ll.append(F.cross_entropy(model(x)[:, -1], y))
                counts["intervention"] += len(y)
                primary = torch.stack(ll).mean()
                aux = primary.new_zeros(())
                if mode != "nll":
                    code = d["language"][0]
                    a, _, _ = imagined_rollout(model, code[:, :anchor],
                                              code[:, anchor:anchor+args.horizon],
                                              shuffled=mode == "shuffled",
                                              margin=.2 if mode == "contrastive" else None)
                    b, _, _ = imagined_rollout(model, x[:, :ia], x[:, ia:ia+args.horizon],
                                              shuffled=mode == "shuffled",
                                              margin=.2 if mode == "contrastive" else None)
                    aux = (a.mean() + b.mean()) / 2
                    forecast_states += (len(code)+len(x))*args.horizon
                total = primary + args.weight*aux
                assert torch.isfinite(total)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if i % 30 == 0 or i == args.steps:
                    curve.append({"step": i, "nll": float(primary.detach()), "latent": float(aux.detach())})
            elapsed = perf_counter()-started
            row = {"seed": seed, "mode": mode, "updates": args.steps,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "supervised_bytes": counts, "aux_trajectory_states": forecast_states,
                   "curve": curve, "seconds": elapsed, "prior_tasks": evaluate(model, held),
                   "interventions": {name: score_interventions(model, panel)
                                     for name, panel in panels.items()},
                   "held_api_behavior": evaluate_behavior(model, held_behavior, True),
                   "held_forecast": forecast_score(model, held["language"][0][:16], 48, args.horizon)}
            if seed == args.seeds[0]:
                path = args.out/f"{mode}.npz"
                np.savez_compressed(path, **{k: v.detach().numpy() for k,v in model.state_dict().items()})
                row["weight_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                reload = UnifiedSequence(width=32, memory=True)
                with np.load(path) as w:
                    reload.load_state_dict({k: torch.tensor(w[k]) for k in w.files})
                assert evaluate(reload, held) == row["prior_tasks"]
            rows.append(row)
            report = {"rows": rows, "source_manifest": data.manifest(),
                      "behavior_manifest": source_manifest(), "held_behavior_panel_sha256": panel_digest(held_behavior),
                      "device": "CPU", "torch": str(torch.__version__), "horizon": args.horizon,
                      "weight": args.weight, "batch_per_task": 4, "contrastive_margin": .2 if args.contrastive else None,
                      "scope": "same UnifiedSequence parameters, data, initialization, steps; aux extra compute"}
            (args.out/"results.json").write_text(json.dumps(report, indent=2)+"\n")
            print(seed, mode, elapsed, row["prior_tasks"]["language"]["bpb"],
                  {k:(v["free_exact"],v["paired_exact"]) for k,v in row["interventions"].items()},
                  sum(v["model"]["exact"] for v in row["held_api_behavior"].values()),
                  row["held_forecast"]["true_distances"],flush=True)


if __name__ == "__main__":
    main()
