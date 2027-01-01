"""Capacity and learned prefix-copy comparison, paired actual string/path behavior."""
import argparse
import hashlib
import inspect
import json
import math
import ntpath
import operator
import random
import string
import sys
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.adaptive_cognition_training import CopySequence
from agi_ai.independent_semantics import _greedy, _score_batch, make_pairs
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import evaluate as old_evaluate

TRAIN = {
    "str.removeprefix": str.removeprefix, "str.removesuffix": str.removesuffix,
    "str.replace": str.replace, "str.join": str.join, "str.partition": str.partition,
}
HELD = {
    "operator.concat": operator.concat, "ntpath.basename": ntpath.basename,
    "ntpath.dirname": ntpath.dirname,
}
FUNCTIONS = TRAIN | HELD


@dataclass(frozen=True)
class Example:
    family: str
    call: bytes
    result: bytes


def arguments(family, rng, long=False):
    def nonce():
        return "".join(rng.choices(string.ascii_lowercase, k=rng.randint(4, 5) if long else rng.randint(2, 3)))
    words = []
    while len(words) < 3:
        word = nonce()
        if word not in words:
            words.append(word)
    a, b, c = words
    if family in ("str.removeprefix", "str.removesuffix"):
        return (a+b, a), (b+a, a)
    if family == "str.replace":
        return (a+b, a, c), (b+a, a, c)
    if family == "str.join":
        return ("-", [a, b, c]), ("-", [b, a, c])
    if family == "str.partition":
        return (a+"-"+b, "-"), (b+"-"+a, "-")
    if family == "operator.concat":
        return (a, b), (b, a)
    if family in ("ntpath.basename", "ntpath.dirname"):
        return (a+"\\"+b,), (b+"\\"+a,)
    raise ValueError(family)


def example(family, args):
    s = family + "(" + ", ".join(map(repr, args)) + ")"
    return Example(family, s.encode(), (repr(FUNCTIONS[family](*args))+"\n").encode())


def pair(family, rng, *, long=False, forbidden=()):
    for _ in range(2000):
        a, b = (example(family, args) for args in arguments(family, rng, long))
        if a.result == b.result or a.call in forbidden or b.call in forbidden:
            continue
        assert a.call != b.call and Counter(a.call) == Counter(b.call)
        return (b, a) if rng.getrandbits(1) else (a, b)
    raise RuntimeError("unable to sample independent counterfactual")


def prompt(case, support):
    doc = inspect.getdoc(FUNCTIONS[case.family]).splitlines()[0].encode() + b"\n"
    return doc + b"".join(s.call + b" => " + s.result for s in support) + case.call + b" => "


def support(family, rng, forbidden):
    return [pair(family, rng, forbidden=forbidden)[0] for _ in range(2)]


def panel(families, seed, n=8):
    rng = random.Random(seed)
    unique, queries = set(), []
    for family in families:
        for _ in range(n):
            a, b = pair(family, rng, long=True, forbidden=unique)
            unique |= {a.call, b.call}
            queries.append((a, b))
    rows = {}
    for a, b in queries:
        s = support(a.family, rng, unique)
        rows.setdefault(a.family, []).extend([(a, s), (b, s)])
    return rows


def encode(rows):
    prompts = [prompt(c, s) for c, s in rows]
    seq = [p + c.result for p, (c, _) in zip(prompts, rows, strict=True)]
    n = max(len(s) for s in seq)-1
    x, y = torch.zeros(len(rows), n, dtype=torch.long), torch.zeros(len(rows), n, dtype=torch.long)
    seen, target = torch.zeros_like(x, dtype=torch.bool), torch.zeros_like(x, dtype=torch.bool)
    for i, (p, s) in enumerate(zip(prompts, seq, strict=True)):
        x[i, :len(s)-1] = torch.tensor(list(s[:-1]))
        y[i, :len(s)-1] = torch.tensor(list(s[1:]))
        seen[i, :len(s)-1] = True
        target[i, len(p)-1:len(s)-1] = True
    return x, y, seen, target


def row_loss(model, batch):
    x, y, seen, target = batch
    return F.cross_entropy(model(x, mask=seen)[target], y[target])


def old_loss(model, data):
    x, y, target = data
    # Cut trailing padding, retaining the full observed prefix.
    trim = int(target.nonzero()[:, 1].max())+1
    return F.cross_entropy(model(x[:, :trim])[target[:, :trim]], y[:, :trim][target[:, :trim]])


@torch.no_grad()
def eval_panel(model, rows, *, limit=24, old=False):
    """Exact free generation and strict changed-answer pair correctness."""
    result = {}
    model.eval()
    for family, cases in rows.items():
        actual, guesses, nearest, losses, foil_losses, counts = [], [], [], [], [], []
        for i in range(0, len(cases), 8):
            section = cases[i:i+8]
            ps = [p.prompt if old else prompt(*p) for p in section]
            ans = [p.answer if old else p[0].result for p in section]
            alt = [ans[j ^ 1] for j in range(len(ans))]
            ll, ct = _score_batch(model, ps, ans)
            w, wc = _score_batch(model, ps, alt)
            losses.extend([l/c for l, c in zip(ll, ct, strict=True)])
            foil_losses.extend([l/c for l, c in zip(w, wc, strict=True)])
            counts.extend(ct)
            guesses.extend(_greedy(model, ps, limit=limit))
            actual.extend(ans)
            if not old:
                nearest.extend(max(s, key=lambda e: SequenceMatcher(None, e.call, c.call).ratio()).result
                               for c, s in section)
        def metric(outputs, actual=actual):
            correct = [a == b for a, b in zip(actual, outputs, strict=True)]
            return {"exact": sum(correct), "paired_exact": sum(a and b for a, b in zip(correct[::2], correct[1::2]))}
        ranks = [a < b for a, b in zip(losses, foil_losses, strict=True)]
        result[family] = {
            "n": len(actual), "pairs": len(actual)//2, "model": metric(guesses),
            "answer_bpb": sum(l*c for l, c in zip(losses, counts, strict=True))/sum(counts)/math.log(2),
            "paired_rank": sum(a and b for a, b in zip(ranks[::2], ranks[1::2])),
            "rank": sum(ranks), "answers": [a.hex() for a in actual], "generated": [g.hex() for g in guesses],
        }
        if not old:
            result[family]["nearest_demo"] = metric(nearest)
    model.train()
    return result


class NoCopy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask=None):
        return self.model(ids, mask, disable_copy=True)


def new_model(mode):
    return {"copy31": lambda: CopySequence(31), "delta32": lambda: UnifiedSequence(32),
            "delta64": lambda: UnifiedSequence(64)}[mode]()


def manifest():
    out = {}
    for family, fn in FUNCTIONS.items():
        module = sys.modules.get(family.split(".")[0])
        if getattr(module, "__file__", None) and Path(module.__file__).is_file():
            source = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        else:
            source = None
        out[family] = {"doc_sha256": hashlib.sha256(inspect.getdoc(fn).encode()).hexdigest(), "source_sha256": source}
    return out


def digest(rows):
    h = hashlib.sha256()
    for family in rows:
        for c, s in rows[family]:
            h.update(prompt(c, s)+b"\0"+c.result+b"\0")
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--seeds", type=int, nargs="+", default=[283, 293])
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    seen, held = panel(TRAIN, 9418, args.pairs), panel(HELD, 9419, args.pairs)
    exclusion = {c.call for p in [seen, held] for cases in p.values() for c, _ in cases}
    independent = {f:[c for p in ps for c in p] for f, ps in make_pairs(seed=2913, pairs=4).items()}
    results = []
    for seed in args.seeds:
        data = SequenceData(seed=seed)
        rng = random.Random(seed)
        r = {t: random.Random(seed+10000+i) for i, t in enumerate(("language", "semantic", "memory", "correction"))}
        batches = []
        unique_calls = set()
        for _ in range(args.steps):
            examples = []
            for _ in range(3):
                f = rng.choice(tuple(TRAIN))
                a, b = pair(f, rng, forbidden=exclusion)
                unique_calls.update((a.call, b.call))
                s = support(f, rng, exclusion | {a.call, b.call})
                examples.extend([(a, s), (b, s)])
            batches.append((encode(examples), {t:data.batch(t,batch_size=4,rng=r[t]) for t in r}))
        hold = {t:data.batch(t, split="held", batch_size=32, rng=random.Random(52991+i))
                for i,t in enumerate(r)}
        for mode in ("delta32", "delta64", "copy31"):
            torch.manual_seed(seed)
            model = new_model(mode)
            opt = torch.optim.AdamW(model.parameters(),lr=.003)
            counts = {"behavior":0, **{t:0 for t in r}}
            curve = []
            started = perf_counter()
            for i, (new, old_batch) in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                sem = row_loss(model, new)
                old = {t:old_loss(model, b) for t,b in old_batch.items()}
                loss = .50*sem + .25*old["language"] + .05*old["semantic"] + .1*old["memory"]+.1*old["correction"]
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                counts["behavior"] += int(new[-1].sum())
                for t,b in old_batch.items():
                    counts[t] += int(b[-1].sum())
                if (i+1)%35==0 or i+1==args.steps:
                    curve.append({"step":i+1,"behavior_loss":float(sem.detach()),
                                  **{t:float(v.detach()) for t,v in old.items()}})
            seconds = perf_counter()-started
            row = {"seed":seed,"mode":mode,"updates":args.steps,
                   "parameters":sum(p.numel() for p in model.parameters()),
                   "seen_query_unique":len(unique_calls),"supervised_bytes":counts,"train_seconds":seconds,
                   "old_tasks":old_evaluate(model,hold),"seen_long":eval_panel(model,seen),
                   "held_families":eval_panel(model,held),"independent_source":eval_panel(model,independent,old=True),
                   "curve":curve}
            if mode=="copy31":
                row["copy_disabled_held"]=eval_panel(NoCopy(model),held)
            if seed==args.seeds[0]:
                path=args.out/f"{mode}.npz"
                np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
                row["weight_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
                other=new_model(mode)
                with np.load(path, allow_pickle=False) as saved:
                    other.load_state_dict({k:torch.tensor(saved[k]) for k in saved.files})
                assert old_evaluate(other,hold)==row["old_tasks"]
                row["reload_verified"]=True
            results.append(row)
            blob={"rows":results,"train":list(TRAIN),"held":list(HELD),"python":sys.version,
                  "torch":str(torch.__version__),"manifest":manifest(),"language":data.manifest(),
                  "seen_sha256":digest(seen),"held_sha256":digest(held),"generation_limit":24,
                  "loss_weights":{"behavior":.5,"language":.25,"semantic":.05,"memory":.1,"correction":.1}}
            (args.out/"results.json").write_text(json.dumps(blob,indent=2)+"\n")
            print(seed,mode,round(seconds,2),sum(f["model"]["exact"] for f in row["seen_long"].values()),
                  sum(f["model"]["exact"] for f in row["held_families"].values()),
                  sum(f["model"]["paired_exact"] for f in row["held_families"].values()),flush=True)


if __name__=="__main__":
    main()
