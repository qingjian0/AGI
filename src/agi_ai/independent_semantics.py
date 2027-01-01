"""Independent, outcome-only source-and-call CPython assessment.

The oracle executes only explicitly allowlisted local stdlib functions. The
model receives source and invocation bytes, not ASTs, argument tensors, or
candidate IDs. Same-byte-multiset counterfactuals expose order-insensitive
shortcuts; the alternative is not provided to the freely generating model.
"""
from __future__ import annotations

import calendar
import hashlib
import inspect
import random
import string
import textwrap
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher


@dataclass(frozen=True)
class Case:
    family: str
    call: bytes
    prompt: bytes
    answer: bytes


FUNCTIONS = {
    "calendar.weekday": calendar.weekday,
    "string.capwords": string.capwords,
    "textwrap.shorten": textwrap.shorten,
}


def source(family: str) -> bytes:
    return inspect.getsource(FUNCTIONS[family]).encode("utf-8")


def _case(family: str, args: tuple) -> Case:
    call = f"{family.split('.')[-1]}({', '.join(repr(a) for a in args)})".encode()
    prompt = source(family) + b"\n>>> " + call + b"\n"
    answer = repr(FUNCTIONS[family](*args)).encode("utf-8") + b"\n"
    # calendar.weekday may return IntEnum on Python 3.12 and above.
    if family == "calendar.weekday":
        answer = str(int(FUNCTIONS[family](*args))).encode("ascii") + b"\n"
    return Case(family, call, prompt, answer)


def _arguments(family: str, rng: random.Random) -> tuple[tuple, tuple]:
    if family == "calendar.weekday":
        year = rng.randint(1000, 9999)
        # Two valid dates whose raw invocation byte multiset is identical.
        a, b = rng.sample(range(1, 10), 2)
        return (year, a, b), (year, b, a)
    a = "".join(rng.choices(string.ascii_lowercase, k=3))
    b = "".join(rng.choices(string.ascii_lowercase, k=3))
    if family == "textwrap.shorten":
        c = "".join(rng.choices(string.ascii_lowercase, k=3))
        return (a + " " + b + " " + c, 9), (b + " " + a + " " + c, 9)
    return (a + " " + b,), (b + " " + a,)


def make_pairs(seed: int = 2027, pairs: int = 16, *, forbidden=(), families=None):
    """Return independent changed-outcome pairs, controlled for byte-multiset shortcuts."""
    rng = random.Random(seed)
    seen = set(forbidden)
    output = {}
    families = tuple(FUNCTIONS) if families is None else tuple(families)
    if pairs < 1:
        raise ValueError("pairs must be positive")
    for family in families:
        if family not in FUNCTIONS:
            raise ValueError("unapproved function")
        rows = []
        for _ in range(pairs * 500):
            args, foil = _arguments(family, rng)
            x, y = _case(family, args), _case(family, foil)
            if (x.prompt == y.prompt or x.answer == y.answer
                    or Counter(x.prompt) != Counter(y.prompt)
                    or x.prompt in seen or y.prompt in seen):
                continue
            seen.update((x.prompt, y.prompt))
            if rng.randrange(2):
                x, y = y, x
            rows.append((x, y))
            if len(rows) == pairs:
                break
        if len(rows) != pairs:
            raise RuntimeError("could not construct distinct paired cases")
        output[family] = rows
    return output


def _score_batch(model, prompts, answers):
    import torch
    from torch.nn import functional as F
    device = next(model.parameters()).device
    lengths = [len(p) + len(a) - 1 for p, a in zip(prompts, answers, strict=True)]
    width = max(lengths)
    ids = torch.zeros((len(prompts), width), dtype=torch.long, device=device)
    labels = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    answer_mask = torch.zeros_like(mask)
    for i, (prompt, ans, length) in enumerate(zip(prompts, answers, lengths, strict=True)):
        data = prompt + ans
        ids[i, :length] = torch.tensor(list(data[:-1]), device=device)
        labels[i, :length] = torch.tensor(list(data[1:]), device=device)
        mask[i, :length] = True
        answer_mask[i, len(prompt)-1:length] = True
    logits = model(ids, mask=mask)
    loss = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    return (loss * answer_mask).sum(1).tolist(), answer_mask.sum(1).tolist()


def _greedy(model, prompts, limit=16):
    import torch
    device = next(model.parameters()).device
    rows = [bytearray(p) for p in prompts]
    done = [False] * len(rows)
    for _ in range(limit):
        lengths = [len(r) for r in rows]
        count = len(rows)
        ids = torch.zeros((count, max(lengths)), dtype=torch.long, device=device)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(list(row), device=device)
            mask[i, :len(row)] = True
        logits = model(ids, mask=mask)
        predicted = logits[torch.arange(count, device=device),
                           torch.tensor(lengths, device=device)-1].argmax(-1).tolist()
        for i, symbol in enumerate(predicted):
            if not done[i]:
                rows[i].append(symbol)
                done[i] = symbol == 10
        if all(done):
            break
    return [bytes(row[len(p):]) for row, p in zip(rows, prompts, strict=True)]


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def evaluate_semantics(model, seed=2027, pairs=16, batch=16, *, families=None):
    """Teacher-forced answer log loss and uncued exact/free generation.

    Pair rank requires both true answers to beat the counterpart answer on
    mean answer-byte loss. Greedy exact includes the final newline.
    Baselines train only on a separate 32-case-per-family calibration set.
    """
    import math

    import torch
    training = model.training
    model.eval()
    rows = make_pairs(seed, pairs, families=families)
    prompts = [x.prompt for cases in rows.values() for pair in cases for x in pair]
    calibration = make_pairs(seed + 1, 16, forbidden=prompts, families=families)
    output = {}
    try:
        with torch.no_grad():
            for family, cases in rows.items():
                flat = [x for pair in cases for x in pair]
                cal = [x for pair in calibration[family] for x in pair]
                majority = Counter(x.answer for x in cal).most_common(1)[0][0]
                totals, counts, alternate, alt_counts, greed = [], [], [], [], []
                for i in range(0, len(flat), batch):
                    section = flat[i:i+batch]
                    ps = [x.prompt for x in section]
                    actual = [x.answer for x in section]
                    foils = [flat[j ^ 1].answer for j in range(i, i+len(section))]
                    v, c = _score_batch(model, ps, actual)
                    w, d = _score_batch(model, ps, foils)
                    totals.extend(v)
                    counts.extend(c)
                    alternate.extend(w)
                    alt_counts.extend(d)
                    greed.extend(_greedy(model, ps, limit=max(map(len, actual))+2))
                exact = [g == x.answer for g, x in zip(greed, flat, strict=True)]
                rank = [a/c < b/d for a,b,c,d in zip(totals,alternate,counts,alt_counts,strict=True)]
                near = [max(cal,key=lambda y: SequenceMatcher(None, x.call, y.call).ratio()).answer
                        == x.answer for x in flat]
                maj = [majority == x.answer for x in flat]
                both = lambda got: sum(got[i] and got[i+1] for i in range(0,len(got),2))
                output[family] = {
                    "examples": len(flat), "pairs": len(cases),
                    "answer_bpb": sum(totals) / sum(counts) / math.log(2),
                    "greedy_exact": sum(exact), "paired_greedy_exact": both(exact),
                    "rank": sum(rank), "paired_rank": both(rank),
                    "nearest_exact": sum(near), "nearest_pair_exact": both(near),
                    "majority_exact": sum(maj), "majority_pair_exact": both(maj),
                    "source_sha256": _hash(source(family)),
                    "answer_bytes": sum(counts),
                    "cases": [{"prompt_sha256": _hash(x.prompt),
                               "answer_sha256": _hash(x.answer),
                               "input_bytes": len(x.prompt),
                               "answer_mask_start": len(x.prompt)-1,
                               "answer_mask_length": counts[i],
                               "answer_bpb": totals[i]/counts[i]/math.log(2),
                               "greedy": greed[i].hex(), "answer": x.answer.hex()}
                              for i,x in enumerate(flat)],
                }
    finally:
        model.train(training)
    return output


def evaluate_binary(model, seed=2027, pairs=16, batch=16, *, families=None):
    """Same binary answer interface as joint training, but disjoint call families.

    Within each pair a common proposed return is correct for one call and
    incorrect for the byte-multiset-matched alternative. Neither output label
    nor AST features appear in prompts. Comparison syntax and new function
    names remain distribution shifts.
    """
    import math

    import torch
    training = model.training
    model.eval()
    result = {}
    try:
        with torch.no_grad():
            for family, rows in make_pairs(seed, pairs, families=families).items():
                prompts, answers = [], []
                rng = random.Random(seed+23)
                for a,b in rows:
                    expected = rng.choice((a.answer,b.answer)).rstrip(b"\n")
                    for x in (a,b):
                        prompts.append(family.split('.')[0].encode()+b"."+x.call
                                       +b" == "+expected+b" -> ")
                        answers.append(b"1" if x.answer.rstrip(b"\n")==expected else b"0")
                true_loss, wrong_loss, correct = [], [], []
                for i in range(0,len(prompts),batch):
                    ps, ans = prompts[i:i+batch],answers[i:i+batch]
                    v,_ = _score_batch(model, ps, ans)
                    w,_ = _score_batch(model, ps, [b"0" if y==b"1" else b"1" for y in ans])
                    true_loss.extend(v)
                    wrong_loss.extend(w)
                    g = _greedy(model,ps,limit=1)
                    correct.extend(x==y for x,y in zip(g,ans,strict=True))
                rank = [x<y for x,y in zip(true_loss,wrong_loss,strict=True)]
                both = lambda got: sum(got[i] and got[i+1] for i in range(0,len(got),2))
                result[family]={"examples":len(prompts),"pairs":len(rows),
                                "greedy_exact":sum(correct),"paired_greedy_exact":both(correct),
                                "rank":sum(rank),"paired_rank":both(rank),
                                "answer_bpb":sum(true_loss)/len(true_loss)/math.log(2),
                                "majority_exact":len(rows),"majority_pair_exact":0,
                                "pairs_sha256": _hash(b"".join(p+b"\x00"+a+b"\x00"
                                    for p,a in zip(prompts,answers,strict=True)))}
    finally:
        model.train(training)
    return result
