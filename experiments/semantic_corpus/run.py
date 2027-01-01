"""Fine-tune shared sequence weights on real docstring/behavior matching."""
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

from agi_ai.semantic_corpus import (
    lexical_guess,
    logits_at_answer,
    make_groups,
    source_manifest,
)
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import evaluate, score


def counts(correct):
    return {
        "n": len(correct), "exact": sum(correct),
        "swapped_pair_exact": sum(all(correct[i:i+2]) for i in range(0, len(correct), 2)),
        "four_way_exact": sum(all(correct[i:i+4]) for i in range(0, len(correct), 4)),
        "groups": len(correct)//4,
    }


@torch.no_grad()
def assess(model, groups):
    model.eval()
    output = {}
    for family in sorted({g[0].family for g in groups}):
        flat = [row for g in groups if g[0].family == family for row in g]
        got, binary, loss = [], [], 0.
        for i in range(0, len(flat), 16):
            logits, y = logits_at_answer(model, flat[i:i+16])
            got.extend((logits.argmax(-1) == y).tolist())
            binary.extend((logits[:, 48:50].argmax(-1) + 48 == y).tolist())
            loss += float(F.cross_entropy(logits, y, reduction="sum"))
        output[family] = {
            "free": counts(got), "binary_rank": counts(binary),
            "answer_bpb": loss/len(flat)/math.log(2),
            "constant": counts([x.answer == b"0" for x in flat]),
            "lexical": counts([lexical_guess(x) == x.answer for x in flat]),
        }
    model.train()
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seeds", nargs="+", type=int, default=[241, 251])
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(__file__).parent.parent/"unified_sequence"/"delta_joint.npz"
    result = {
        "source_manifest": source_manifest(), "rows": [], "steps_per_arm": args.steps,
        "initial_weight": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "scope": "actual CPython doc paragraphs, sampled calls and opaque operation matching",
    }
    held = make_groups("held", 93071, 16)
    seen_holdout = make_groups("train", 93072, 16)
    prohibited = [row.prompt for g in seen_holdout for row in g]
    corpus = make_groups("train", 93073, 128, forbidden=prohibited)
    result["train_groups"] = len(corpus)
    result["held_groups"] = len(held)
    result["seen_family_held_groups"] = len(seen_holdout)
    data = SequenceData(seed=93074, context=128)
    old = {t: data.batch(t, split="held", batch_size=32,
                         rng=random.Random(93075+i))
           for i, t in enumerate(("language", "semantic", "memory", "correction"))}
    result["code_manifest"] = data.manifest()
    for seed in args.seeds:
        rng = random.Random(seed)
        batches = [rng.sample(corpus, 2) for _ in range(args.steps)]
        rehearsal = [(data.batch("language", batch_size=8, rng=rng),
                      data.batch("memory", batch_size=8, rng=rng),
                      data.batch("correction", batch_size=8, rng=rng))
                     for _ in range(args.steps)]
        for arm in ("doc_only", "joint"):
            model = UnifiedSequence(width=32, memory=True)
            with np.load(checkpoint) as w:
                model.load_state_dict({k: torch.tensor(w[k]) for k in w.files})
            if not result["rows"]:
                result["initial"] = {"held": assess(model, held),
                                     "seen_family": assess(model, seen_holdout),
                                     "old": evaluate(model, old)}
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            start = perf_counter()
            for step, groups in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                flat = [row for g in groups for row in g]
                logits, labels = logits_at_answer(model, flat)
                doc_loss = F.cross_entropy(logits, labels)
                losses = [doc_loss]
                if arm == "joint":
                    losses.extend(score(model, b)[0] for b in rehearsal[step])
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            row = {"seed": seed, "arm": arm, "steps": args.steps,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "train_seconds": perf_counter()-start,
                   "doc_examples": args.steps*8,
                   "rehearsal_examples": args.steps*24 if arm == "joint" else 0,
                   "final_doc_loss": float(doc_loss.detach()),
                   "held": assess(model, held), "seen_family": assess(model, seen_holdout),
                   "old": evaluate(model, old)}
            if seed == args.seeds[0]:
                path = args.out/(arm+".npz")
                np.savez_compressed(path, **{k:v.detach().numpy()
                                            for k,v in model.state_dict().items()})
                other = UnifiedSequence(width=32, memory=True)
                with np.load(path) as w:
                    other.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
                assert assess(other, held) == row["held"]
                row["weight_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            result["rows"].append(row)
            print(seed, arm, row["train_seconds"], flush=True)
            (args.out/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
