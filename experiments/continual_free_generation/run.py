"""Empirical per-capability trust region over actual AdamW proposals."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import string
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.adaptive_cognition_training import CopySequence
from agi_ai.independent_semantics import _greedy, _score_batch
from agi_ai.sequence_data import SequenceData
from experiments.adaptive_cognition_training.run import TRAIN as OLD_FUNCTIONS
from experiments.adaptive_cognition_training.run import (
    encode,
    eval_panel,
    old_loss,
    panel,
    row_loss,
)
from experiments.unified_sequence.run import TASKS, evaluate

OUT = Path(__file__).parent
BASE = OUT.parent / "adaptive_cognition_training/copy31.npz"
TRAIN = {n: getattr(str, n) for n in ("upper", "lower", "swapcase")}
HELD = {n: getattr(str, n) for n in ("capitalize", "casefold")}
MODES = ("joint", "low_lr", "trust")


def sample_pair(name, rng, *, longer=False):
    alphabet = string.ascii_letters
    n = rng.randint(3, 4) if not longer else rng.randint(5, 7)
    fn = (TRAIN | HELD)[name]
    while True:
        a = "".join(rng.choices(alphabet, k=n))
        b = a[::-1]
        if fn(a) != fn(b):
            break
    return name, a, b


def prompt(name, x, support):
    fn = (TRAIN | HELD)[name]
    doc = inspect.getdoc(fn).splitlines()[0]
    # Raw documentation and observed demonstrations. No supplied target role.
    return (doc + "\n" + "".join(f"str.{name}({s!r}) => {fn(s)!r}\n" for s in support)
            + f"str.{name}({x!r}) => ").encode()


def case_rows(names, seed, count, *, longer=False, forbidden=()):
    rng = random.Random(seed)
    seen = set(forbidden)
    rows = []
    for _ in range(count):
        while True:
            name = rng.choice(tuple(names))
            _, a, b = sample_pair(name, rng, longer=longer)
            if (name, a) not in seen and (name, b) not in seen:
                break
        seen.update(((name, a), (name, b)))
        support = ["aBz", "Xqv"]
        fn = names[name]
        pp = [prompt(name, x, support) for x in (a, b)]
        assert Counter(pp[0]) == Counter(pp[1])
        for x, p in zip((a, b), pp, strict=True):
            rows.append((name, x, p, (repr(fn(x))+"\n").encode()))
    return rows


def batch_rows(rows):
    length = max(len(p)+len(a)-1 for _, _, p, a in rows)
    x = torch.zeros((len(rows), length), dtype=torch.long)
    y = torch.zeros_like(x)
    obs, target = torch.zeros_like(x, dtype=torch.bool), torch.zeros_like(x, dtype=torch.bool)
    for i, (_, _, p, a) in enumerate(rows):
        s = p+a
        x[i, :len(s)-1] = torch.tensor(list(s[:-1]))
        y[i, :len(s)-1] = torch.tensor(list(s[1:]))
        obs[i, :len(s)-1] = True
        target[i, len(p)-1:len(s)-1] = True
    return x, y, obs, target


@torch.no_grad()
def task_score(model, rows):
    res = {}
    model.eval()
    for name in dict.fromkeys(row[0] for row in rows):
        group = [row for row in rows if row[0] == name]
        answers, guesses, rank = [], [], []
        numerator, count = 0., 0
        for k in range(0, len(group), 8):
            section = group[k:k+8]
            ps, ans = [r[2] for r in section], [r[3] for r in section]
            losses, n = _score_batch(model, ps, ans)
            alt, m = _score_batch(model, ps, [ans[i ^ 1] for i in range(len(ans))])
            rank.extend(a/b < c/d for a,b,c,d in zip(losses,n,alt,m,strict=True))
            numerator += sum(losses)
            count += sum(n)
            guesses.extend(_greedy(model, ps, limit=24))
            answers.extend(ans)
        good = [a == b for a,b in zip(answers,guesses,strict=True)]
        res[name] = {"n": len(group), "exact": sum(good), "paired_exact": sum(a and b for a,b in zip(good[::2],good[1::2])),
                         "paired_rank": sum(a and b for a,b in zip(rank[::2],rank[1::2])),
                         "bpb": numerator/count/np.log(2), "answer_bytes": count,
                         "noncopy_answers": sum(not set(a).issubset(set(p)) for _,_,p,a in group),
                         "generated": [g.hex() for g in guesses], "answers": [a.hex() for a in answers]}
    model.train()
    return res


@torch.no_grad()
def guard_score(model, anchor):
    return torch.stack([old_loss(model, b) if t != "copy" else row_loss(model, b)
                        for t,b in anchor.items()])


@torch.no_grad()
def interpolate_proposal(params, before, after, admissible, max_halves=3):
    """Largest tested dyadic step satisfying all empirical guards, else restore.

    Adam moments and step counts still advance; this is proposal filtering, not
    conventional constrained Adam or a certificate outside the anchor panel.
    """
    for h in range(max_halves+1):
        fraction = 2. ** -h
        for p,b,a in zip(params,before,after,strict=True):
            p.copy_(b + fraction*(a-b))
        if admissible():
            return fraction, h+1
    for p,b in zip(params,before,strict=True):
        p.copy_(b)
    return 0., max_halves+1


def digest_rows(rows):
    return hashlib.sha256(b"\0".join(p+a for _,_,p,a in rows)).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--seeds", type=int, nargs="+", default=[307, 317])
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(BASE) as w:
        initial = {k: torch.tensor(w[k]) for k in w.files}
    data = SequenceData(context=128)
    held_new = case_rows(HELD, 8181, 24, longer=True)
    held_seen = case_rows(TRAIN, 8282, 24, longer=True)
    forbidden = {(n,x) for n,x,_,_ in held_seen+held_new}
    old_copy = panel(OLD_FUNCTIONS, 6781, n=2)
    replay_copy = panel(OLD_FUNCTIONS, 6782, n=2)
    assert not ({c.call for cases in old_copy.values() for c,_ in cases}
                & {c.call for cases in replay_copy.values() for c,_ in cases})
    anchor_copy = encode([r for cases in replay_copy.values() for r in cases])
    rows = []
    for seed in args.seeds:
        held_old = {t:data.batch(t,split="held",batch_size=24,rng=random.Random(seed+5000+i))
                    for i,t in enumerate(TASKS)}
        anchor = {t:data.batch(t,batch_size=4,rng=random.Random(seed+6000+i))
                  for i,t in enumerate(TASKS)}
        anchor["copy"] = anchor_copy
        # Fixed trust anchor is part of both arms' observed training data.
        rngs = [random.Random(seed+7000+i) for i in range(4)]
        train_examples = case_rows(TRAIN, seed, args.steps*3, forbidden=forbidden)
        batches = [(batch_rows(train_examples[i*6:(i+1)*6]),
                    {t:data.batch(t,batch_size=4,rng=rngs[j]) for j,t in enumerate(TASKS)})
                   for i in range(args.steps)]
        model = CopySequence(31)
        model.load_state_dict(initial)
        base = guard_score(model,anchor)
        warm = {"old": evaluate(model,held_old), "old_copy": eval_panel(model,old_copy),
                    "new": task_score(model,held_new), "seen": task_score(model,held_seen)}
        for mode in MODES:
            model.load_state_dict(initial)
            opt = torch.optim.AdamW(model.parameters(), lr=.00025 if mode=="low_lr" else .001)
            params = list(model.parameters())
            fractions, checks, curve = [], 0, []
            started = perf_counter()
            for i,(new,old) in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                loss = row_loss(model,new)+.25*sum(old_loss(model,b) for b in old.values())
                # Same anchor supervision and same exposure for all arms.
                loss += .1*sum(old_loss(model,b) if t!="copy" else row_loss(model,b) for t,b in anchor.items())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.)
                if mode == "trust":
                    before = [v.detach().clone() for v in params]
                opt.step()
                if mode == "trust":
                    after = [v.detach().clone() for v in params]
                    # Absolute fixed initial guard, 0.06 nats/byte tolerance each.
                    frac, count = interpolate_proposal(params,before,after,
                        lambda model=model, anchor=anchor, base=base: bool((guard_score(model,anchor)<=base+.06).all()), max_halves=3)
                    fractions.append(frac)
                    checks += count
                else:
                    fractions.append(1.)
                if (i+1)%15==0 or i+1==args.steps:
                    curve.append({"step": i+1, "train_loss": float(loss.detach()), "guard": guard_score(model,anchor).tolist()})
            row = {"seed": seed, "mode": mode, "updates": args.steps, "warm": warm,
                       "final": {"old": evaluate(model,held_old), "old_copy": eval_panel(model,old_copy),
                                  "new": task_score(model,held_new),"seen": task_score(model,held_seen)},
                       "train_seconds": perf_counter()-started, "anchor_initial": base.tolist(),
                       "anchor_final": guard_score(model,anchor).tolist(), "fractions": fractions, "checks": checks,
                       "curve": curve, "train_sha256": digest_rows(train_examples),
                       "new_target_bytes": sum(int(b[0][-1].sum()) for b in batches),
                       "old_target_bytes": {t:sum(int(b[1][t][-1].sum()) for b in batches) for t in TASKS},
                       "anchor_target_bytes": {t:int(b[-1].sum()) for t,b in anchor.items()}}
            path=args.out/f"{mode}_{seed}.npz"
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row["weight_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            other=CopySequence(31)
            with np.load(path) as w:
                other.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
            assert evaluate(other,held_old)==row["final"]["old"]
            rows.append(row)
            (args.out/"results.json").write_text(json.dumps({"rows": rows,"train": list(TRAIN),"held": list(HELD),
                "checkpoint_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),"parameters": sum(p.numel() for p in params),
                "seeds": args.seeds,"actual_updates": len(rows)*args.steps,"held_new_sha256": digest_rows(held_new),
                "held_seen_sha256": digest_rows(held_seen),"anchor_keys": list(anchor),"manifest": data.manifest(),
                "torch": str(torch.__version__),"threads": 1,"device": "CPU"},indent=2)+"\n")
            print(seed,mode,sum(r["exact"] for r in row["final"]["new"].values()),
                  sum(r["exact"] for r in row["final"]["seen"].values()),
                  row["final"]["old"]["language"]["bpb"],sum(fractions)/len(fractions),checks,flush=True)


if __name__=="__main__":
    main()
