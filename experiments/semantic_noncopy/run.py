"""Noncopyable integer behavior: shared latent magnitude supervision, raw bytes only."""
import argparse
import hashlib
import inspect
import itertools
import json
import math
import operator
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence

TRAIN = {name: getattr(operator, name) for name in ("add", "sub", "mul", "floordiv", "mod")}
HELD = {"comb": math.comb, "perm": math.perm}
APIS = TRAIN | HELD


@dataclass(frozen=True)
class Call:
    name: str
    a: int
    b: int

    def prompt(self):
        doc = inspect.getdoc(APIS[self.name]).splitlines()[0]
        return f"{doc}\n{APIS[self.name].__module__}.{self.name}({self.a},{self.b}) => ".encode()

    def value(self):
        return APIS[self.name](self.a, self.b)

    def answer(self):
        return f"{self.value()}\n".encode()

    def missing_digit(self):
        return bool(set(self.answer().strip()) & set(b"0123456789") - set(self.prompt()))


def panel(name, rng, n, forbidden=(), long=False):
    """Strict identical-byte-multiset pairs, both requiring unseen output digits."""
    forbidden = set(forbidden)
    out = []
    choices = []
    first = range(100, 1000) if long else range(12, 100)

    def flip(a):
        digits = str(a)
        return int(digits[1] + digits[0] + digits[2:])
    for a, b in itertools.product(first, range(2, 10)):
        c = flip(a)
        if c <= a or len(str(c)) != len(str(a)):
            continue
        if name in HELD and c > 43:
            continue
        p, q = Call(name, a, b), Call(name, c, b)
        if p.value() == q.value() or max(p.value(), q.value()) > 1_000_000:
            continue
        if not (p.missing_digit() and q.missing_digit()):
            continue
        if p.prompt() in forbidden or q.prompt() in forbidden:
            continue
        choices.append((p, q))
    rng.shuffle(choices)
    for p, q in choices[:n]:
        out.extend((p, q) if rng.random() < .5 else (q, p))
    if len(out) < n*2:
        raise ValueError(f"insufficient strict pairs: {name} {len(out)//2}/{n}")
    return out


def encode(rows):
    texts = [r.prompt() + r.answer() for r in rows]
    width = max(map(len, texts))-1
    x = torch.zeros((len(rows), width), dtype=torch.long)
    y = torch.zeros_like(x)
    obs = torch.zeros_like(x, dtype=torch.bool)
    mask = torch.zeros_like(obs)
    for i, (r, raw) in enumerate(zip(rows, texts, strict=True)):
        x[i, :len(raw)-1] = torch.tensor(list(raw[:-1]))
        y[i, :len(raw)-1] = torch.tensor(list(raw[1:]))
        obs[i, :len(raw)-1] = True
        mask[i, len(r.prompt())-1:len(raw)-1] = True
    idx = torch.tensor([len(r.prompt())-1 for r in rows])
    target = torch.tensor([math.log1p(r.value()) for r in rows])
    return x, y, obs, mask, idx, target


class NumericSequence(nn.Module):
    """Shared byte model and training-only scalar observation of its prefix state."""

    def __init__(self, width=32):
        super().__init__()
        self.core = UnifiedSequence(width=width, memory=True)
        self.magnitude = nn.Linear(width, 1)

    def forward(self, ids, mask=None):
        return self.core(ids, mask)

    def supervised(self, batch):
        x, y, obs, mask, idx, target = batch
        states = []
        handle = self.core.decoder.register_forward_pre_hook(lambda _, args: states.append(args[0]))
        try:
            logits = self.core(x, mask=obs)
        finally:
            handle.remove()
        latent = states[0][torch.arange(len(x)), idx]
        estimate = self.magnitude(latent).squeeze(-1)
        text_loss = F.cross_entropy(logits[mask], y[mask])
        scalar = F.smooth_l1_loss(estimate, target)
        # Relative ordering is a distinct structural supervision derived solely
        # from the same true outcomes, no additional oracle data.
        diff = target[::2] - target[1::2]
        pred_diff = estimate[::2] - estimate[1::2]
        pair_loss = F.softplus(-diff.sign()*pred_diff).mean()
        return text_loss, scalar, pair_loss, estimate


def metrics(guesses, answers):
    hit = [p == y for p, y in zip(guesses, answers, strict=True)]
    return {"exact": sum(hit), "paired_exact": sum(a and b for a, b in zip(hit[::2], hit[1::2]))}


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    total, count, predictions, estimated, orders = 0., 0, [], [], []
    for start in range(0, len(rows), 16):
        sample = rows[start:start+16]
        batch = encode(sample)
        loss, _, _, est = model.supervised(batch)
        n = int(batch[3].sum())
        total += float(loss)*n
        count += n
        predictions.extend(_greedy(model, [p.prompt() for p in sample], limit=12))
        val = est.tolist()
        estimated.extend(val)
        orders.extend((val[i] > val[i+1]) == (sample[i].value() > sample[i+1].value())
                      for i in range(0, len(sample), 2) if val[i] != val[i+1])
    answers = [r.answer() for r in rows]
    return dict(**metrics(predictions, answers), n=len(rows), bpb=total/count/math.log(2),
                scalar_order_correct=sum(orders), scalar_mae=float(np.mean(np.abs(
                    np.array(estimated)-np.log1p([r.value() for r in rows])))),
                examples=[{"prompt": r.prompt().decode(), "answer": r.answer().decode(), "generated": p.hex()}
                          for r, p in zip(rows, predictions, strict=True)])


def baseline(test, training):
    # Strong explicit arithmetic is an oracle reference only, not used by the learner.
    # Same training data nearest on known numeric inputs, backoff under unseen API.
    def nearest(r):
        possible = [p for p in training if p.name == r.name] or training
        return min(possible, key=lambda p: abs(p.a-r.a)+abs(p.b-r.b)).answer()
    y = [r.answer() for r in test]
    return {"nearest": metrics([nearest(r) for r in test], y),
                "interpreter": metrics(y, y), "prefix_byte_copy": metrics([b"" for _ in test], y)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seeds", nargs="+", type=int, default=[307, 311])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    tests = {}
    for name in TRAIN:
        tests[f"held_{name}"] = panel(name, random.Random(333), 12)
        tests[f"long_{name}"] = panel(name, random.Random(334), 12, long=True)
    for name in HELD:
        tests[f"unseen_{name}"] = panel(name, random.Random(335), 12)
    forbidden = {r.prompt() for rows in tests.values() for r in rows}
    results = []
    for seed in args.seeds:
        rng = random.Random(seed)
        train = {name: panel(name, rng, 24, forbidden) for name in TRAIN}
        flat = list(itertools.chain.from_iterable(train.values()))
        assert not forbidden.intersection(r.prompt() for r in flat)
        data = SequenceData(seed)
        batches = []
        for _ in range(args.steps):
            rows = []
            for _ in range(6):
                choices = rng.choice(list(train.values()))
                i = 2*rng.randrange(len(choices)//2)
                rows.extend(choices[i:i+2])
            batches.append((encode(rows), data.batch("language", batch_size=4, rng=rng)))
        hold = data.batch("language", split="held", batch_size=32, rng=random.Random(991))
        for structural in (False, True):
            torch.manual_seed(seed)
            model = NumericSequence()
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            curve = []
            start = perf_counter()
            for step, (numeric, code) in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                nll, scalar, pair, _ = model.supervised(numeric)
                x, y, m = code
                code_loss = F.cross_entropy(model(x)[m], y[m])
                # Identical forward and backward computation, only supervision coefficient differs.
                loss = nll + .5*code_loss + (.25 if structural else 0.)*(scalar+pair)
                assert torch.isfinite(loss)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if (step+1)%40 == 0:
                    curve.append([step+1, float(nll.detach()), float(scalar.detach()),
                                  float(pair.detach()), float(code_loss.detach())])
            x, y, m = hold
            code_bpb = float(F.cross_entropy(model(x)[m], y[m]).detach())/math.log(2)
            name = f"{seed}_{'magnitude' if structural else 'nll'}.npz"
            path = args.out/name
            np.savez_compressed(path, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
            result = {"seed": seed, "structural": structural, "updates": args.steps,
                          "examples": args.steps*12, "distinct_train": len(flat),
                          "answer_target_bytes": sum(int(b[0][3].sum()) for b in batches),
                          "code_target_bytes": args.steps*4*128,
                          "params": sum(p.numel() for p in model.parameters()),
                          "train_seconds": perf_counter()-start, "curve": curve, "old_code_bpb": code_bpb,
                          "panels": {k: evaluate(model, v) for k,v in tests.items()},
                          "baselines": {k: baseline(v, flat) for k,v in tests.items()},
                          "weights": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            results.append(result)
            record = {"results": results, "source_manifest": data.manifest(),
                          "actual_optimizer_updates": sum(r["updates"] for r in results),
                          "generation_limit": 12, "train_names": list(TRAIN), "held_names": list(HELD),
                          "scope": "generated real CPython calls with actual answers, not unrestricted semantic understanding"}
            (args.out/"results.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
            print(seed, structural, result["train_seconds"], code_bpb,
                  {k: (v["exact"], v["paired_exact"], round(v["bpb"], 3), v["scalar_order_correct"])
                   for k,v in result["panels"].items()}, flush=True)


if __name__ == "__main__":
    main()
