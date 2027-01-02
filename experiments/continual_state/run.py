"""Constrained rehearsal: select compact old episode banks by prompt geometry.

Compare stratified uniform, raw-byte histogram, and learned hidden-state
coverage using the same inherited raw-byte model and training schedule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.adaptive_cognition_training import CopySequence
from agi_ai.sequence_data import SequenceData
from experiments.adaptive_cognition_training.run import HELD as OLD_HELD
from experiments.adaptive_cognition_training.run import TRAIN as OLD_TRAIN
from experiments.adaptive_cognition_training.run import (
    encode,
    eval_panel,
    old_loss,
    panel,
    prompt,
    row_loss,
)
from experiments.continual_free_generation.run import batch_rows, case_rows, task_score
from experiments.unified_sequence.run import TASKS, evaluate

OUT = Path(__file__).parent
BASE = OUT.parent / "adaptive_cognition_training/copy31.npz"
TRAIN = {n: getattr(str, n) for n in ("upper", "lower", "swapcase")}
HELD = {n: getattr(str, n) for n in ("capitalize", "casefold")}
MODES = ("uniform", "histogram", "state")


def coreset(vectors, k, start):
    """Farthest-first coverage, using prompts only and deterministic ties."""
    if vectors.ndim != 2 or not 1 <= k <= len(vectors) or not 0 <= start < len(vectors):
        raise ValueError("invalid coreset shape or size")
    v = F.normalize(vectors.float(), dim=-1)
    d = (1 - v @ v.T).clamp_min(0)
    selected = [start]
    nearest = d[start].clone()
    for _ in range(k - 1):
        nearest[selected] = -1
        nxt = int(nearest.argmax())
        selected.append(nxt)
        nearest = torch.minimum(nearest, d[nxt])
    return selected


@torch.no_grad()
def representations(model, cases):
    prompts = [prompt(*case) for case in cases]
    lengths = torch.tensor([len(p) for p in prompts])
    ids = torch.zeros(len(prompts), int(lengths.max()), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(list(p), dtype=torch.long)
    mask = torch.arange(ids.shape[1])[None, :] < lengths[:, None]
    states = []
    hook = model.base.norm.register_forward_hook(lambda module, args, out: states.append(out))
    try:
        model.base(ids, mask=mask)
    finally:
        hook.remove()
    state, = states
    # Causal states at the final observed byte and mean observed state.
    end = state[torch.arange(len(ids)), lengths - 1]
    mean = (state * mask[..., None]).sum(1) / lengths[:, None]
    hist = torch.zeros(len(ids), 256)
    hist.scatter_add_(1, ids, mask.float())
    return hist, torch.cat((end, mean), -1)


def load_model():
    model = CopySequence(31)
    with np.load(BASE) as weights:
        model.load_state_dict({k: torch.tensor(weights[k]) for k in weights.files})
    return model


def sha(cases):
    digest = hashlib.sha256()
    for c, s in cases:
        digest.update(prompt(c, s))
        digest.update(b"\0")
        digest.update(c.result)
        digest.update(b"\0")
    return digest.hexdigest()


def generate_bank(model, bank, seed, k):
    retained = {mode: {} for mode in MODES}
    indices = {mode: {} for mode in MODES}
    cover = {mode: {} for mode in MODES}
    rng = random.Random(seed)
    for name, cases in bank.items():
        hist, hidden = representations(model, cases)
        random_order = rng.sample(range(len(cases)), k)
        vectors = {"uniform": hidden, "histogram": hist, "state": hidden}
        for mode in MODES:
            picks = random_order if mode == "uniform" else coreset(vectors[mode], k, random_order[0])
            indices[mode][name] = picks
            retained[mode][name] = [cases[p] for p in picks]
            dist = (1 - F.normalize(hidden, dim=-1) @ F.normalize(hidden[picks], dim=-1).T).clamp_min(0)
            cover[mode][name] = float(dist.min(1).values.max())
    return retained, indices, cover


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--seeds", type=int, nargs="+", default=[941, 947])
    p.add_argument("--bank-pairs", type=int, default=8)
    p.add_argument("--retained", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    data = SequenceData(context=128)
    old_eval = panel(OLD_TRAIN | OLD_HELD, 102983, n=3)
    seen_new = case_rows(TRAIN, 102984, 12, longer=True)
    held_new = case_rows(HELD, 102985, 12, longer=True)
    forbidden_new = {(n, x) for n, x, _, _ in seen_new + held_new}
    old_queries = {c.call for group in old_eval.values() for c, _ in group}
    results = []
    for seed in args.seeds:
        bank = panel(OLD_TRAIN, seed + 50000, n=args.bank_pairs)
        bank_queries = {c.call for group in bank.values() for c, _ in group}
        assert old_queries.isdisjoint(bank_queries)
        model = load_model()
        retained, indices, cover = generate_bank(model, bank, seed, args.retained)
        # Identical sampled slot indices and family order; selection is the
        # only difference in old episodes. Fixed auxiliary rows shared.
        rng = random.Random(seed + 60000)
        schedule = [[(name, rng.randrange(args.retained)) for name in bank] for _ in range(args.steps)]
        train = case_rows(TRAIN, seed, args.steps * 2, forbidden=forbidden_new)
        assert forbidden_new.isdisjoint({(n, x) for n, x, _, _ in train})
        aux_rng = [random.Random(seed + 70000 + i) for i in range(len(TASKS))]
        batches = [(batch_rows(train[4*i:4*(i+1)]),
                    {t: data.batch(t, batch_size=2, rng=aux_rng[j]) for j,t in enumerate(TASKS)})
                   for i in range(args.steps)]
        old_tasks = {t: data.batch(t, split="held", batch_size=24, rng=random.Random(seed+80000+j))
                     for j,t in enumerate(TASKS)}
        warm = {"old_copy": eval_panel(model, old_eval),
                "old_tasks": evaluate(model, old_tasks),
                "seen": task_score(model, seen_new), "held": task_score(model, held_new)}
        for mode in MODES:
            model = load_model()
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            counter = {name: [0]*args.retained for name in bank}
            curve = []
            replay_bytes = 0
            begin = perf_counter()
            for (new, aux), picks in zip(batches, schedule, strict=True):
                cases = [retained[mode][name][i] for name,i in picks]
                for name,i in picks:
                    counter[name][i] += 1
                old_batch = encode(cases)
                replay_bytes += int(old_batch[-1].sum())
                opt.zero_grad(set_to_none=True)
                loss = row_loss(model, new) + .35*row_loss(model, old_batch)
                loss += .25*sum(old_loss(model, b) for b in aux.values())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                curve.append(float(loss.detach()))
            duration = perf_counter() - begin
            final = {"old_copy": eval_panel(model, old_eval),
                     "old_tasks": evaluate(model, old_tasks),
                     "seen": task_score(model, seen_new), "held": task_score(model, held_new)}
            path = args.out / f"{mode}_{seed}.npz"
            np.savez_compressed(path, **{k: v.detach().numpy() for k,v in model.state_dict().items()})
            row = {"mode":mode, "seed":seed, "updates":args.steps, "warm":warm, "final":final,
                   "train_seconds":duration, "old_bank_indices":indices[mode],
                   "max_state_distance":cover[mode], "slot_counts":counter,
                   "replay_rows":args.steps*len(bank), "replay_target_bytes":replay_bytes,
                   "retained_prompt_result_bytes":sum(len(prompt(c,s))+len(c.result) for cases in retained[mode].values() for c,s in cases),
                   "new_target_bytes":sum(int(b[0][-1].sum()) for b in batches),
                   "new_train_sha256":hashlib.sha256(b"\0".join(p+a for _,_,p,a in train)).hexdigest(),
                   "old_bank_sha256":sha([x for cases in bank.values() for x in cases]),
                   "replay_sha256":sha([x for cases in retained[mode].values() for x in cases]),
                   "weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                   "loss":curve}
            results.append(row)
            (args.out / "results.json").write_text(json.dumps(
                {"rows":results, "actual_updates":sum(r["updates"] for r in results),
                 "base_sha256":hashlib.sha256(BASE.read_bytes()).hexdigest(), "manifest":data.manifest(),
                 "seeds":args.seeds, "bank_episodes_per_family":args.bank_pairs*2,
                 "retained_per_family":args.retained, "parameters":sum(v.numel() for v in model.parameters()),
                 "old_eval_sha256":sha([x for cases in old_eval.values() for x in cases]),
                 "torch":str(torch.__version__), "device":"CPU", "threads":1}, indent=2)+"\n")
            print(seed, mode, "old", sum(r["model"]["exact"] for r in final["old_copy"].values()),
                  "seen", sum(r["exact"] for r in final["seen"].values()),
                  "held", sum(r["exact"] for r in final["held"].values()), "time",duration,flush=True)


if __name__ == "__main__":
    main()
