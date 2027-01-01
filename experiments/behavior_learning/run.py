"""Paired actual-output learning plus real-code rehearsal in one byte decoder."""
import argparse
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.behavior_learning import (
    HELD,
    TRAIN,
    encode,
    evaluation_panel,
    panel_digest,
    prompt,
    source_manifest,
    training_batch,
)
from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence


def losses(model, examples, ordered):
    x, y, observed, target = encode(examples, ordered=ordered)
    logits = model(x, mask=observed)
    nll = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    return (nll*target).sum(1), target.sum(1)


@torch.no_grad()
def evaluate(model, panel, ordered):
    model.eval()
    output = {}
    for family, rows in panel.items():
        flat = [row for pair in rows for row in pair]
        actual, guesses, nearest, majority, nll, count = [], [], [], [], 0., 0
        for i in range(0, len(flat), 8):
            section = flat[i:i+8]
            ll, ct = losses(model, section, ordered)
            nll += float(ll.sum())
            count += int(ct.sum())
            # Fixed generation horizon, not target-conditioned. Stops only at
            # generated newline or when the public 24-byte budget is exhausted.
            guesses.extend(_greedy(model, [prompt(c, s, ordered=ordered) for c, s in section], limit=24))
            for case, supp in section:
                actual.append(case.answer)
                near = max(supp, key=lambda c: SequenceMatcher(None, c.call, case.call).ratio())
                nearest.append(near.answer)
                majority.append(Counter(s.answer for s in supp).most_common(1)[0][0])
        def metrics(outputs, actual=actual):
            same = [a == b for a, b in zip(actual, outputs, strict=True)]
            return {"exact": sum(same), "paired_exact": sum(a and b for a, b in zip(same[::2], same[1::2]))}
        output[family] = {
            "examples": len(flat), "pairs": len(rows), "bpb": nll/count/math.log(2),
            "model": metrics(guesses), "nearest_demo": metrics(nearest),
            "majority_demo": metrics(majority), "ended_with_newline": sum(g.endswith(b"\n") for g in guesses),
            "answers": [a.hex() for a in actual], "outputs": [g.hex() for g in guesses],
        }
    model.train()
    return output


def code_loss(model, data):
    x, y, mask = data
    logits = model(x)
    return F.cross_entropy(logits[mask], y[mask])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--seeds", type=int, nargs="+", default=[263, 269])
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--contrastive", action="store_true",
                   help="Only ordered arm with paired training contrast")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    seen, seen_forbidden = evaluation_panel(TRAIN, 7011, args.pairs)
    held, held_forbidden = evaluation_panel(HELD, 7013, args.pairs)
    forbidden = seen_forbidden | held_forbidden
    allrows = []
    for seed in args.seeds:
        data = SequenceData(seed=seed)
        codes = random.Random(seed + 100)
        rng = random.Random(seed + 200)
        batches = [(training_batch(rng, 8, forbidden),
                    data.batch("language", batch_size=4, rng=codes))
                   for _ in range(args.steps)]
        hold_code = data.batch("language", split="held", batch_size=32, rng=random.Random(31337))
        for ordered in ((True,) if args.contrastive else (True, False)):
            torch.manual_seed(seed)
            model = UnifiedSequence(width=32, memory=True)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            curve, supervised = [], 0
            start = perf_counter()
            for i, (examples, raw) in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                nll, count = losses(model, examples, ordered)
                sem = nll.sum()/count.sum()
                lang = code_loss(model, raw)
                loss = (sem+lang)/2
                if args.contrastive:
                    # The paired alternative is observed only during training.
                    # Teacher-forced score difference regularizes query binding.
                    foils = [(replace(c, answer=examples[j ^ 1][0].answer), supp)
                             for j, (c, supp) in enumerate(examples)]
                    wrong, wc = losses(model, foils, ordered)
                    loss = loss + .5 * F.relu(.5 + nll/count - wrong/wc).mean()
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                supervised += int(count.sum())
                if (i+1)%30 == 0 or i+1 == args.steps:
                    curve.append([i+1, float(sem.detach()), float(lang.detach())])
            seconds = perf_counter()-start
            result = {"seed": seed, "ordered": ordered, "contrastive": args.contrastive, "updates": args.steps,
                      "params": sum(p.numel() for p in model.parameters()),
                      "behavior_target_bytes": supervised,
                      "code_target_bytes": args.steps*4*128, "train_seconds": seconds,
                      "curve": curve, "seen_families": evaluate(model, seen, ordered),
                      "held_families": evaluate(model, held, ordered),
                      "held_code_bpb": float(code_loss(model, hold_code).detach())/math.log(2)}
            if seed == args.seeds[0]:
                name = ("contrastive" if args.contrastive else "ordered") if ordered else "sorted_query"
                path = args.out/f"{name}.npz"
                np.savez_compressed(path, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
                result["weight_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            allrows.append(result)
            doc = {"rows": allrows, "training_functions": list(TRAIN),
                   "held_functions": list(HELD), "seen_panel_sha256": panel_digest(seen),
                   "held_panel_sha256": panel_digest(held), "torch": str(torch.__version__),
                   "behavior_sources": source_manifest(), "language_sources": data.manifest(), "device": "CPU", "threads": 1,
                   "budget": {"steps": args.steps, "behavior_batch": 8, "language_batch": 4,
                              "answer_generation_limit": 24}}
            (args.out/"results.json").write_text(json.dumps(doc, indent=2)+"\n")
            print(seed, ordered, seconds, result["held_code_bpb"],
                  {k:v["model"] for k,v in result["held_families"].items()}, flush=True)


if __name__ == "__main__":
    main()
