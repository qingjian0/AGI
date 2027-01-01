"""Independent surface-feature shortcut audit of SequenceData, no neural model."""

import ast
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from agi_ai.sequence_data import HELD_FUNCTIONS, TRAIN_FUNCTIONS, SequenceData

N = 2000


def samples(data, task, split, seed):
    x, y, mask = data.batch(task, split, N, random.Random(seed))
    if task == "language":
        return [(bytes(a.tolist()), bytes(b.tolist())) for a,b in zip(x,y,strict=True)]
    result = []
    for a,b,m in zip(x,y,mask,strict=True):
        idx = m.nonzero().flatten().tolist()
        assert len(idx) == 1
        result.append((bytes(a[:idx[0]+1].tolist()).decode(), chr(int(b[idx[0]]))))
    return result


def literals(prompt):
    # Parse only literals from a structurally validated generator; never execute.
    call = ast.parse(prompt.removesuffix(" -> "), mode="eval").body
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Attribute)
    args = list(call.args)
    if isinstance(call.func.value, ast.Constant):
        args.insert(0,call.func.value)
    assert all(isinstance(a, ast.Constant) for a in args)
    return call.func.attr, [str(a.value) for a in args]


def features(prompt):
    _, vals = literals(prompt)
    a = vals[0]
    b = vals[1] if len(vals) > 1 else ""
    low = sum(c.islower() for c in a)
    upp = sum(c.isupper() for c in a)
    dig = sum(c.isdigit() for c in a)
    spaces = sum(c.isspace() for c in a)
    alnum = sum(c.isalnum() for c in a)
    punctuation = len(a)-alnum-spaces
    # Function name deliberately excluded. No target output or callable used.
    return [
        len(prompt),len(a),len(b),len(a)-len(b),low,upp,dig,spaces,alnum,punctuation,
        low/len(a),upp/len(a),dig/len(a),spaces/len(a),punctuation/len(a),
        int(bool(b)),int(a==b),int(a[0]==b[0]) if b else 0,
        int(a[-1]==b[-1]) if b else 0,sum(c.isdigit() for c in b),int(a[0]=="/"),
        int("!" in a),
    ]


def shortcut(prompt):
    # Explicit family-conditional surface cue; valid on generator, not generic semantics.
    name, vals = literals(prompt)
    a = vals[0]
    return int({"isalpha": lambda: not re.search(r"[0-9]",a),
                "isdigit": lambda: not re.search(r"[a-z]",a),
                "islower": lambda: a[0].islower(),
                "isupper": lambda: a[0].isupper(),
                "startswith": lambda: not vals[1].isdigit(),
                "isleap": lambda: int(a)%4==0,
                "isalnum": lambda: "!" not in a,
                "isspace": lambda: not re.search(r"[a-z]",a),
                "endswith": lambda: vals[1].isdigit(),
                "isabs": lambda: "/" in a}[name]())


def baseline(train, test):
    x = np.asarray([features(p) for p,_ in train],float)
    y = np.asarray([int(v) for _,v in train])
    z = np.asarray([features(p) for p,_ in test],float)
    t = np.asarray([int(v) for _,v in test])
    mu=x.mean(0); sd=np.maximum(x.std(0),1e-8)
    x=np.column_stack([np.ones(len(x)),(x-mu)/sd])
    z=np.column_stack([np.ones(len(z)),(z-mu)/sd])
    # Fixed ridge; no held model selection.
    w=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(y-.5))
    pred=z@w>=0
    # Strong train-only single binary axis threshold, including both polarities.
    best=(-1,0,0,False)
    for j in range(1,x.shape[1]):
        for v in np.unique(x[:,j]):
            for sense in (False,True):
                p=(x[:,j]>v)==sense
                accuracy=(p==y).mean()
                if accuracy>best[0]:
                    best=(accuracy,j,v,sense)
    _,j,v,sense=best
    tp=(z[:,j]>v)==sense
    return {"ridge_accuracy":float((pred==t).mean()),
            "ridge_both_correct":float((pred==t).reshape(-1,2).all(1).mean()),
            "best_single_feature_train_accuracy":float(best[0]),
            "single_feature_held_accuracy":float((tp==t).mean()),
            "single_feature_held_both_correct":float((tp==t).reshape(-1,2).all(1).mean())}


def mem_metrics(rows):
    counts=Counter(); revised=Counter(); rng=random.Random(99)
    for p,a in rows:
        *writes,q=p[:-1].split(";")
        kv=[v.split("=") for v in writes]
        matching=[v for k,v in kv if k==q]
        guesses={"last_value":kv[-1][1],"first_value":kv[0][1],
                 "last_matching":matching[-1],"first_matching":matching[0],
                 "random_digit":str(rng.randrange(10))}
        changed=int(len(matching)>1)
        revised[str(changed)]+=1
        for name,g in guesses.items():
            counts[name]+=g==a
            counts[f"{name}_changed{changed}"]+=g==a
    return {"correct_counts":dict(counts),"revision_counts":dict(revised),"examples":len(rows),
            "label_histogram":dict(Counter(a for _,a in rows))}


def main():
    data=SequenceData(context=128)
    results={"n_each_split":N,"data_manifest":data.manifest(),"tasks":{}}
    for task in ("semantic","memory","correction","language"):
        train=samples(data,task,"train",111)
        held=samples(data,task,"held",222)
        a={p for p,_ in train}; b={p for p,_ in held}
        row={"train_unique_prompts":len(a),"held_unique_prompts":len(b),
             "exact_prompt_overlap":len(a&b)}
        if task=="semantic":
            assert all(train[i][1]!=train[i+1][1] and held[i][1]!=held[i+1][1]
                       for i in range(0,N,2))
            row.update({"train_labels":dict(Counter(v for _,v in train)),
                        "held_labels":dict(Counter(v for _,v in held)),
                        "train_family_counts":dict(Counter(literals(p)[0] for p,_ in train)),
                        "held_family_counts":dict(Counter(literals(p)[0] for p,_ in held)),
                        "same_train_surface_baseline":baseline(train,held),
                        "generator_specific_cue_correct":sum(shortcut(p)==int(v) for p,v in held)})
            # Independent held calibration for measuring surface shortcuts; extra labels, not fair model baseline.
            # remove complete pairs only to maintain pair alignment
            orig=samples(data,task,"held",333)
            c=[r for i in range(0,len(orig),2)
               if all(p not in b for p,_ in orig[i:i+2]) for r in orig[i:i+2]]
            row["held_calibration_examples"]=len(c)
            row["extra_held_label_surface_diagnostic"]=baseline(c,held)
            row["held_fn_set_matches"]=set(row["held_family_counts"])==set(HELD_FUNCTIONS)
            row["train_fn_set_matches"]=set(row["train_family_counts"])==set(TRAIN_FUNCTIONS)
        elif task!="language":
            row["held_metrics"]=mem_metrics(held)
        else:
            train_grams={p[i:i+32] for p,_ in train for i in range(len(p)-31)}
            row["sampled_held_windows_with_shared_32gram"]=sum(
                any(p[i:i+32] in train_grams for i in range(len(p)-31))
                for p,_ in held)
        results["tasks"][task]=row
    Path(__file__).with_name("results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results["tasks"],indent=2))


if __name__=="__main__":
    main()
