"""Compare final supervision with extra true intermediate-state feedback."""
import argparse
import hashlib
import inspect
import json
import math
import platform
import random
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_data import SequenceData
from agi_ai.trajectory_learning import (
    APIS,
    Pipeline,
    encode,
    make_panel,
    panel_digest,
    sample_pair,
)
from agi_ai.unified_sequence import UnifiedSequence


def score(model, batch):
    x, y, obs, mask = batch
    logits = model(x, mask=obs)
    cross = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    return cross[mask].mean()


def code_loss(model, batch):
    x, y, mask = batch
    return F.cross_entropy(model(x)[mask], y[mask])


def metrics(pred, actual):
    exact = [a == b for a, b in zip(pred, actual, strict=True)]
    return {"exact": sum(exact), "paired_exact": sum(a and b for a, b in zip(exact[::2], exact[1::2]))}


def baselines(panel, train):
    rows = [p for pair in panel for p in pair]
    # Explicit fixed partial-execution controls, not neural or admissible at runtime.
    answers = [p.answer() for p in rows]
    return {
        "whole_interpreter": metrics(answers, answers),
        "last_only": metrics([Pipeline(p.start, p.operations[-1:]).answer() for p in rows], answers),
        "first_only": metrics([Pipeline(p.start, p.operations[:1]).answer() for p in rows], answers),
        "nearest_train": metrics([max(train, key=lambda q: SequenceMatcher(None, q.prompt(), p.prompt()).ratio()).answer()
                                  for p in rows], answers),
    }


@torch.no_grad()
def evaluate(model, panel):
    model.eval()
    rows = [p for pair in panel for p in pair]
    actual = [[p.answer(trace) for p in rows] for trace in (False, True)]
    result = {}
    for trace, answers in zip((False, True), actual, strict=True):
        total, count, guesses = 0., 0, []
        for i in range(0, len(rows), 16):
            section = rows[i:i+16]
            batch = encode(section, trace)
            n = int(batch[-1].sum())
            total += float(score(model, batch))*n
            count += n
            # Independent fixed public horizon, never derived from answer length.
            guesses.extend(_greedy(model, [p.prompt(trace) for p in section], limit=24))
        result["trace" if trace else "final"] = {
            **metrics(guesses, answers), "examples": len(rows), "pairs": len(panel),
            "bpb": total/count/math.log(2), "outputs": [g.hex() for g in guesses],
            "answers": [a.hex() for a in answers],
        }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--seeds", type=int, nargs="+", default=[281, 283, 293])
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    panels, forbidden = {}, set()
    for i, split in enumerate(("seen", "composition", "depth3", "api")):
        panels[split], forbidden = make_panel(split, 8820+i, a.pairs, forbidden)
    results = []
    for seed in a.seeds:
        rng, code_rng = random.Random(seed+10000), random.Random(seed+20000)
        data = SequenceData(seed)
        samples = []
        unique = {}
        for _ in range(a.steps):
            rows = []
            while len(rows) < 8:
                pair = sample_pair(rng, "train")
                if any(p.prompt() in forbidden for p in pair):
                    continue
                rows.extend(pair)
            unique.update((p.prompt(), p) for p in rows)
            samples.append((encode(rows), encode(rows, True),
                            data.batch("language", batch_size=4, rng=code_rng)))
        hold = data.batch("language", split="held", batch_size=32, rng=random.Random(991))
        bline = {k: baselines(v, list(unique.values())) for k, v in panels.items()}
        for trace_supervised in (False, True):
            torch.manual_seed(seed)
            model = UnifiedSequence(width=32, memory=True)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            curve, final_count, trace_count = [], 0, 0
            start = perf_counter()
            for i, (fin, trace, lang) in enumerate(samples):
                opt.zero_grad(set_to_none=True)
                f, t, c = score(model, fin), score(model, trace), code_loss(model, lang)
                # Identical forwards/backwards; the control's trace gradient is zero.
                loss = .5*(f+c) + (.25 if trace_supervised else 0.)*t
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                final_count += int(fin[-1].sum())
                trace_count += int(trace[-1].sum())
                if (i+1) % 40 == 0 or i+1 == a.steps:
                    curve.append([i+1, float(f.detach()), float(t.detach()), float(c.detach())])
            elapsed = perf_counter()-start
            row = {
                "seed": seed, "trace_supervised": trace_supervised, "steps": a.steps,
                "parameters": sum(p.numel() for p in model.parameters()),
                "unique_train_programs": len(unique), "final_target_bytes": final_count,
                "trace_forward_target_bytes": trace_count,
                "trace_supervised_bytes": trace_count if trace_supervised else 0,
                "code_target_bytes": a.steps*4*128, "curve": curve,
                "seconds": elapsed, "held_code_bpb": float(code_loss(model, hold).detach())/math.log(2),
                "panels": {k: evaluate(model, v) for k, v in panels.items()}, "baselines": bline,
            }
            if seed == a.seeds[0]:
                path = a.out/("trace.npz" if trace_supervised else "final_only.npz")
                np.savez_compressed(path, **{k:v.detach().numpy() for k,v in model.state_dict().items()})
                row["weight_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                restored = UnifiedSequence(width=32, memory=True)
                with np.load(path, allow_pickle=False) as weights:
                    restored.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
                assert all(torch.equal(v, restored.state_dict()[k]) for k,v in model.state_dict().items())
                assert evaluate(restored, panels["composition"]) == row["panels"]["composition"]
            results.append(row)
            doc = {
                "actual_optimizer_updates": sum(r["steps"] for r in results),
                "scope": "synthetic integer pipelines, actual trusted Python API execution, not arbitrary program or language understanding",
                "python": platform.python_version(), "torch": str(torch.__version__),
                "sources": {k: {"module": v.__module__, "name": v.__name__,
                                "doc_sha256": hashlib.sha256(inspect.getdoc(v).encode()).hexdigest()}
                            for k,v in APIS.items()},
                "language_manifest": data.manifest(), "code_batch": 4,
                "behavior_batch": 8, "fixed_generation_limit": 24,
                "panel_sha256": {k: panel_digest(v) for k,v in panels.items()},
                "rows": results,
            }
            (a.out/"results.json").write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n")
            print(seed, trace_supervised, round(elapsed,2), round(row["held_code_bpb"],4),
                  {k: (v["final"]["exact"], v["final"]["paired_exact"], v["trace"]["exact"])
                   for k,v in row["panels"].items()}, flush=True)


if __name__ == "__main__":
    main()
