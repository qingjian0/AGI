"""Independent fixed-policy free-generation audit of learned byte copying."""
import hashlib
import json
import math
import random
import string
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.adaptive_cognition_training import run as prior

OUT = Path(__file__).parent
OLD = OUT.parent / "adaptive_cognition_training"
NEW = {"str.capitalize": str.capitalize, "str.swapcase": str.swapcase,
       "str.lstrip": str.lstrip}
LIMIT = 24
WIDTH = 4


def new_case(family, args):
    call = (family + "(" + ", ".join(map(repr, args)) + ")").encode()
    return prior.Example(family, call, (repr(NEW[family](*args))+"\n").encode())


def new_pair(family, rng, forbidden):
    while True:
        a, b = ("".join(rng.choices(string.ascii_lowercase, k=4)) for _ in range(2))
        if a[0] == b[0]:
            continue
        x, y = ((a+b, a[0]), (b+a, a[0])) if family == "str.lstrip" else ((a+b,), (b+a,))
        cases = new_case(family, x), new_case(family, y)
        if all(c.call not in forbidden for c in cases):
            assert Counter(cases[0].call) == Counter(cases[1].call)
            assert cases[0].result != cases[1].result
            return cases


def panel():
    prior.FUNCTIONS.update(NEW)
    rng = random.Random(47521)
    # Recover the actual original short training calls and both previous held panels.
    previous = json.loads((OLD/"results.json").read_text())
    exclusion = {c.call for f in (prior.panel(prior.TRAIN, 9418), prior.panel(prior.HELD, 9419))
                 for cases in f.values() for c, _ in cases}
    train = set()
    trng = random.Random(previous["rows"][0]["seed"])
    for _ in range(previous["rows"][0]["updates"]):
        for _ in range(3):
            f = trng.choice(tuple(prior.TRAIN))
            a, b = prior.pair(f, trng, forbidden=exclusion)
            s = prior.support(f, trng, exclusion | {a.call, b.call})
            train.update(c.call for c in (a,b,*s))
    used = exclusion | train
    cases = []
    for family in (*prior.HELD, *NEW):
        def sample(long, family=family):
            if family in NEW:
                return new_pair(family, rng, used)
            return prior.pair(family, rng, long=long, forbidden=used)
        for _ in range(4):
            a, b = sample(True)
            used.update((a.call,b.call))
            s = []
            for _ in range(2):
                demo, _ = sample(False)
                used.add(demo.call)
                s.append(demo)
            cases.extend(((a,s),(b,s)))
    assert len({c.call for c,_ in cases}) == len(cases)
    assert not train & {c.call for c,_ in cases}
    return cases, len(train)


def batch_logits(model, rows):
    lengths = torch.tensor(list(map(len,rows)))
    ids = torch.zeros((len(rows), int(lengths.max())), dtype=torch.long)
    mask = torch.arange(ids.shape[1])[None,:] < lengths[:,None]
    for i,row in enumerate(rows):
        ids[i,:len(row)] = torch.tensor(list(row))
    return model(ids,mask=mask)[torch.arange(len(rows)), lengths-1].log_softmax(-1)


def beam(model, prompts, width=WIDTH, limit=LIMIT):
    """Fixed raw cumulative log-probability; newline completion; no oracle."""
    beams = [[(b"",0.)] for p in prompts]
    work = 0
    for _ in range(limit):
        active = [(i,seq,score) for i,b in enumerate(beams) for seq,score in b
                  if not seq.endswith(b"\n")]
        if not active:
            break
        work += len(active)
        logp = batch_logits(model, [prompts[i]+s for i,s,_ in active])
        values, symbols = logp.topk(width)
        candidate = [[(s,v) for s,v in b if s.endswith(b"\n")] for b in beams]
        for (i,s,v), vals, syms in zip(active,values.tolist(),symbols.tolist(),strict=True):
            candidate[i].extend((s+bytes([k]),v+wt) for k,wt in zip(syms,vals,strict=True))
        beams = [sorted(c,key=lambda x:x[1],reverse=True)[:width] for c in candidate]
    return beams, work


def teacher(model, p, a):
    ll = batch_logits(model, [p+a[:i] for i in range(len(a))])
    probs = ll[torch.arange(len(a)),torch.tensor(list(a))]
    top = ll.argmax(-1)
    ranks = (ll > probs[:,None]).sum(-1)+1
    return {"nll":-float(probs.sum()), "top1":[int(x)==t for x,t in zip(top,a,strict=True)],
            "ranks":ranks.tolist(), "teacher_prediction":bytes(top.tolist()).hex()}


def nearest(case,support):
    return max(support,key=lambda e:SequenceMatcher(None,e.call,case.call).ratio()).result


def edit_copy(case,support):
    """Label-free at query time: project nearest demo's answer via call alignment."""
    demo = max(support,key=lambda e:SequenceMatcher(None,e.call,case.call).ratio())
    # Substitute changed call spans in demo answer, longest spans first. No
    # knowledge of particular function; all bytes come from visible examples.
    changes = [(demo.call[i:j],case.call[k:l])
               for tag,i,j,k,l in SequenceMatcher(None,demo.call,case.call,autojunk=False).get_opcodes()
               if tag=="replace" and j>i]
    out = demo.result
    for before,after in sorted(changes,key=lambda x:-len(x[0])):
        out = out.replace(before,after)
    return out


def prefix_len(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def summarize(rows):
    n=len(rows)
    def paired(key):
        return sum(a[key] and b[key] for a,b in zip(rows[::2],rows[1::2],strict=True))
    result={"n":n,"pairs":n//2,"answer_bpb":sum(r["nll"] for r in rows)/sum(r["target_length"] for r in rows)/math.log(2)}
    for k in ("rank","greedy_exact","beam_exact","beam_contains","nearest_exact","edit_copy_exact"):
        result[k]=sum(r[k] for r in rows)
        result["paired_"+k]=paired(k)
    result["first_byte_correct"]=sum(r["teacher_top1"][0] for r in rows)
    result["teacher_tokens_correct"]=sum(sum(r["teacher_top1"]) for r in rows)
    result["target_tokens"]=sum(r["target_length"] for r in rows)
    result["eos_teacher_correct"]=sum(r["teacher_top1"][-1] for r in rows)
    result["greedy_eos"]=sum(r["greedy_terminated"] for r in rows)
    result["greedy_length_match"]=sum(r["greedy_length_match"] for r in rows)
    result["greedy_prefix_bytes"]=sum(r["greedy_prefix"] for r in rows)
    result["repeat_target_tokens"]=sum(r["repeat_n"] for r in rows)
    result["repeat_teacher_correct"]=sum(r["repeat_ok"] for r in rows)
    result["new_byte_target_tokens"]=sum(r["novel_n"] for r in rows)
    result["new_byte_teacher_correct"]=sum(r["novel_ok"] for r in rows)
    # After an incorrect prefix, compare position-aligned free and teacher
    # outputs. An edit shifts positions, so report as a descriptive diagnostic,
    # not a causal estimate of exposure bias.
    result["after_divergence_target_bytes"]=sum(r["target_length"]-min(r["target_length"],r["greedy_prefix"]+1) for r in rows)
    result["after_divergence_teacher_correct"]=sum(sum(r["teacher_top1"][r["greedy_prefix"]+1:]) for r in rows)
    result["after_divergence_free_correct"]=sum(
        sum(x==y for x,y in zip(bytes.fromhex(r["answer"])[r["greedy_prefix"]+1:],
                                bytes.fromhex(r["greedy"])[r["greedy_prefix"]+1:])) for r in rows)
    result["repeated_tail_8"]=sum(len(g)>=8 and len(set(g[-8:]))==1
                                  for g in (bytes.fromhex(r["greedy"]) for r in rows))
    result["prefix_histogram"]=dict(Counter(r["greedy_prefix"] for r in rows))
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    rows, training_calls = panel()
    output={"policy":{"width":WIDTH,"limit":LIMIT,"score":"sum log probability, no normalization; newline stops",
                      "fixed_before_test":True,"training_updates":0,"test_seed":47521},
            "training_distinct_calls":training_calls, "manifest":prior.manifest(),"models":[]}
    for mode in ("delta32","copy31"):
        start=perf_counter()
        path=OLD/f"{mode}.npz"
        model=prior.new_model(mode).eval()
        with np.load(path,allow_pickle=False) as saved:
            model.load_state_dict({k:torch.tensor(saved[k]) for k in saved.files})
        evidence=[]; work=[0,0]
        for i in range(0,len(rows),4):
            section=rows[i:i+4]
            ps=[prior.prompt(c,s) for c,s in section]
            greedy,g=beam(model,ps,width=1); beams,b=beam(model,ps)
            work[0]+=g;work[1]+=b
            for j,((c,s),p,gr,bm) in enumerate(zip(section,ps,greedy,beams,strict=True)):
                ans=c.result
                t=teacher(model,p,ans)
                alt=section[j^1][0].result
                wrong=teacher(model,p,alt)
                guess=gr[0][0]
                repeated=[k for k,v in enumerate(ans) if v in ans[:k]]
                novel=[k for k,v in enumerate(ans) if v not in p]
                evidence.append({"family":c.family,"call":c.call.hex(),"prompt_sha256":hashlib.sha256(p).hexdigest(),
                    "answer":ans.hex(),"greedy":guess.hex(),"beam":[[x.hex(),v] for x,v in bm],
                    "target_length":len(ans),"greedy_prefix":prefix_len(guess,ans),
                    "teacher_top1":t["top1"],"teacher_ranks":t["ranks"],"nll":t["nll"],
                    "foil_nll":wrong["nll"],"rank":t["nll"]/len(ans)<wrong["nll"]/len(alt),
                    "greedy_exact":guess==ans,"beam_exact":bm[0][0]==ans,"beam_contains":any(x==ans for x,_ in bm),
                    "greedy_length_match":len(guess)==len(ans),"greedy_terminated":guess.endswith(b"\n"),
                    "nearest_exact":nearest(c,s)==ans,"edit_copy_exact":edit_copy(c,s)==ans,
                    "repeat_n":len(repeated),"repeat_ok":sum(t["top1"][k] for k in repeated),
                    "novel_n":len(novel),"novel_ok":sum(t["top1"][k] for k in novel)})
        summary=summarize(evidence)
        output["models"].append({"mode":mode,"weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "summary":summary,"old_held_families":summarize([r for r in evidence if r["family"] in prior.HELD]),
            "new_families":summarize([r for r in evidence if r["family"] in NEW]),
            "forward_rows":work,"seconds":perf_counter()-start,"cases":evidence})
        (OUT/"results.json").write_text(json.dumps(output,indent=2)+"\n")
        print(mode,summary,work,flush=True)


if __name__=="__main__":
    main()
