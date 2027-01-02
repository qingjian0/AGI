"""Extended matched warm-start training with actual CPU checkpoint recovery."""
import argparse
import hashlib
import json
import math
import random
import sysconfig
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_checkpoint import load_checkpoint, save_checkpoint
from agi_ai.sequence_data import TRAIN as CODE_TRAIN
from agi_ai.sequence_data import SequenceData
from experiments.semantic_noncopy.run import (
    HELD,
    TRAIN,
    NumericSequence,
    baseline,
    encode,
    metrics,
    panel,
)
from experiments.unified_sequence.run import evaluate as old_evaluate

BASE = Path(__file__).parents[1] / "semantic_noncopy" / "307_nll.npz"
TASKS = ("language", "semantic", "memory", "correction")


def prior_prompts():
    """Recreate source experiment's exact train/test prompts before selecting fresh data."""
    tests = []
    for name in TRAIN:
        tests += panel(name, random.Random(333), 12)
        tests += panel(name, random.Random(334), 12, long=True)
    for name in HELD:
        tests += panel(name, random.Random(335), 12)
    forbidden = {r.prompt() for r in tests}
    rng = random.Random(307)
    for name in TRAIN:
        forbidden.update(r.prompt() for r in panel(name, rng, 24, {r.prompt() for r in tests}))
    return forbidden


def build_data(seed):
    old = prior_prompts()
    used = set(old)
    held = {}
    for name in TRAIN:
        for long in (False, True):
            group = panel(name, random.Random(9041 + int(long)), 8, used, long=long)
            held[f"{'long' if long else 'same'}_{name}"] = group
            used.update(r.prompt() for r in group)
    for name in HELD:
        group = panel(name, random.Random(9043), 3, used)
        held[f"unseen_{name}"] = group
        used.update(r.prompt() for r in group)
    rng = random.Random(seed)
    training = []
    for name in TRAIN:
        for long in (False, True):
            group = panel(name, rng, 32, used, long=long)
            training.extend((group[i], group[i+1]) for i in range(0, len(group), 2))
            used.update(r.prompt() for r in group)
    assert not old.intersection(r.prompt() for pair in training for r in pair)
    return training, held, len(old)


def new_model():
    model = NumericSequence()
    with np.load(BASE, allow_pickle=False) as weights:
        model.load_state_dict({name: torch.tensor(weights[name]) for name in weights.files})
    return model


def independent_code(data, n=32):
    """Additional held document; reject every train-shared 32-gram."""
    file = Path(sysconfig.get_path("stdlib")) / "textwrap.py"
    raw = file.read_bytes()
    grams = {v[i:i+32] for name in CODE_TRAIN for v in [data.docs[name]]
             for i in range(len(v)-31)}
    starts = [i for i in range(len(raw)-128)
              if all(raw[j:j+32] not in grams for j in range(i, i+98))]
    rng = random.Random(6789)
    selected = rng.sample(starts, n)
    x = torch.tensor([list(raw[i:i+128]) for i in selected])
    y = torch.tensor([list(raw[i+1:i+129]) for i in selected])
    return (x, y, torch.ones_like(x, dtype=torch.bool)), {
        "module": "textwrap", "sha256": hashlib.sha256(raw).hexdigest(),
        "eligible_windows": len(starts), "sample_offsets": selected,
        "overlap_screen_bytes": 32,
    }


def loss(model, batch):
    x, y, mask = batch
    return F.cross_entropy(model(x)[mask], y[mask])


@torch.no_grad()
def evaluate(model, groups):
    model.eval()
    result = {}
    for key, rows in groups.items():
        predictions, nll, total = [], 0., 0
        for i in range(0, len(rows), 16):
            sample = rows[i:i+16]
            x, y, obs, target, _, _ = encode(sample)
            nll += float(F.cross_entropy(model(x, mask=obs)[target], y[target], reduction="sum"))
            total += int(target.sum())
            predictions.extend(_greedy(model, [r.prompt() for r in sample], limit=12))
        answers = [r.answer() for r in rows]
        result[key] = {**metrics(predictions, answers), "n": len(rows),
                       "answer_bpb": nll/total/math.log(2),
                       "examples": [{"prompt": r.prompt().decode(), "answer": r.answer().decode(),
                                     "generated": p.hex()}
                                    for r,p in zip(rows, predictions, strict=True)]}
    model.train()
    return result


def checkpoint_metrics(model, groups, old, independent):
    return {"numeric": evaluate(model, groups), "old_tasks": old_evaluate(model, old),
            "independent_code_bpb": float(loss(model, independent).detach())/math.log(2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=480)
    p.add_argument("--seeds", type=int, nargs="+", default=[809])
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    a = p.parse_args()
    if a.steps < 2 or a.steps % 2:
        raise ValueError("steps must be positive and even")
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in a.seeds:
        data = SequenceData(seed)
        training, hold, excluded = build_data(seed)
        train_flat = [row for pair in training for row in pair]
        old = {t: data.batch(t, split="held", batch_size=32, rng=random.Random(9045+i))
               for i,t in enumerate(TASKS)}
        independent, ext_manifest = independent_code(data)
        warm = checkpoint_metrics(new_model(), hold, old, independent)
        for mode in ("constant", "cooldown"):
            rngs = {"numeric": random.Random(seed), **{t: random.Random(seed*100+i)
                    for i,t in enumerate(TASKS)}}
            torch.manual_seed(seed)
            random.seed(seed)
            model = new_model()
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            counts = {t: 0 for t in ("numeric", *TASKS)}
            exposure = hashlib.sha256()
            curve = []
            start = perf_counter()
            half = a.steps//2
            checkpoint = a.out / f".{seed}_{mode}.pt"
            for step in range(a.steps):
                rr = [row for _ in range(4) for row in rngs["numeric"].choice(training)]
                x, y, obs, target, _, _ = encode(rr)
                batches = {t: data.batch(t, batch_size=4 if t=="language" else 2, rng=rngs[t])
                           for t in TASKS}
                for r in rr:
                    exposure.update(r.prompt()+b"\0"+r.answer())
                for t,(bx,by,bmask) in batches.items():
                    for z in (bx,by,bmask):
                        exposure.update(z.numpy().tobytes())
                    counts[t] += int(bmask.sum())
                counts["numeric"] += int(target.sum())
                opt.zero_grad(set_to_none=True)
                nll = F.cross_entropy(model(x, mask=obs)[target], y[target])
                old_losses = {t: loss(model, batches[t]) for t in TASKS}
                total = .6*nll + .25*old_losses["language"] + .05*sum(
                    old_losses[t] for t in TASKS[1:])
                assert torch.isfinite(total)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if (step+1) % max(1, half//2)==0:
                    curve.append({"step":step+1, "numeric_nll":float(nll.detach()),
                                  "code_nll":float(old_losses["language"].detach()),
                                  "learning_rate":opt.param_groups[0]["lr"]})
                if step+1 == half:
                    save_checkpoint(checkpoint, model, opt, rngs, step+1)
                    prev = {k:v.detach().clone() for k,v in model.state_dict().items()}
                    checkpoint_bytes = checkpoint.stat().st_size
                    midpoint = checkpoint_metrics(model, hold, old, independent)
                    model = new_model()
                    opt = torch.optim.AdamW(model.parameters(), lr=.002)
                    rngs = {k:random.Random(0) for k in rngs}
                    cursor = load_checkpoint(checkpoint, model, opt, rngs)
                    assert cursor == half and all(torch.equal(v, model.state_dict()[k])
                                                  for k,v in prev.items())
                    checkpoint.unlink()
                    if mode == "cooldown":
                        for group in opt.param_groups:
                            group["lr"] = .0005
            final = checkpoint_metrics(model, hold, old, independent)
            weights = a.out/f"{seed}_{mode}.npz"
            np.savez_compressed(weights, **{k:v.detach().numpy() for k,v in model.state_dict().items()})
            result = {"seed":seed,"mode":mode,"updates":a.steps,"parameters":sum(
                       x.numel() for x in model.parameters()),"elapsed_seconds":perf_counter()-start,
                      "resume_cursor":cursor,"checkpoint_bytes":checkpoint_bytes,
                      "resume_weight_exact":True,"exposure_sha256":exposure.hexdigest(),
                      "target_bytes":counts,"numeric_examples":8*a.steps,
                      "distinct_numeric_prompts":len(train_flat),"prior_excluded_prompts":excluded,
                      "warm":warm,"midpoint":midpoint,"final":final,"curve":curve,
                      "baselines":{k:baseline(v,train_flat) for k,v in hold.items()},
                      "weights":weights.name,"weights_sha256":hashlib.sha256(weights.read_bytes()).hexdigest()}
            results.append(result)
            if mode == "cooldown":
                assert results[-2]["exposure_sha256"] == result["exposure_sha256"]
            payload = {"results":results,"actual_optimizer_updates":sum(r["updates"] for r in results),
                       "base_sha256":hashlib.sha256(BASE.read_bytes()).hexdigest(),
                       "source_manifest":data.manifest(),"independent_code":ext_manifest,
                       "generation_limit":12,"train_families":list(TRAIN),"held_families":list(HELD),
                       "scope":"Actual CPython numeric calls, noncopy digit required, not general understanding."}
            (a.out/"results.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
            print(seed,mode,round(result["elapsed_seconds"],2), result["target_bytes"],
                  "final code BPB",final["independent_code_bpb"],flush=True)
            print({k:(v["exact"],v["paired_exact"],round(v["answer_bpb"],3))
                   for k,v in final["numeric"].items()},flush=True)


if __name__ == "__main__":
    main()
