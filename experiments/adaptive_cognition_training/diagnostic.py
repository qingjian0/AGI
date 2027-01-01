"""First-seed, non-training diagnostics: short independently generated queries."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.adaptive_cognition_training.run import (
    HELD,
    TRAIN,
    digest,
    eval_panel,
    new_model,
    pair,
    panel,
    prompt,
    support,
)

OUT = Path(__file__).parent


def main():
    torch.set_num_threads(1)
    prior = json.loads((OUT/"results.json").read_text())
    seed = prior["rows"][0]["seed"]
    steps = prior["rows"][0]["updates"]
    long_seen, long_held = panel(TRAIN, 9418), panel(HELD, 9419)
    exclusion = {c.call for p in (long_seen,long_held) for cases in p.values() for c,_ in cases}
    # Reconstruct all training query and demonstration calls from the exact
    # data seed, excluding both from same-length held queries.
    rng = random.Random(seed)
    used=set()
    for _ in range(steps):
        for _ in range(3):
            f=rng.choice(tuple(TRAIN))
            a,b=pair(f,rng,forbidden=exclusion)
            s=support(f,rng,exclusion|{a.call,b.call})
            used.update((a.call,b.call))
            used.update(c.call for c in s)
    panel_rows={}
    rng = random.Random(2987)
    held=set()
    for f in TRAIN:
        for _ in range(6):
            a,b=pair(f,rng,forbidden=used|held|exclusion)
            held.update((a.call,b.call))
            s=support(f,rng,{a.call,b.call})
            panel_rows.setdefault(f,[]).extend([(a,s),(b,s)])
    assert not used & held
    rows=[]
    for mode in ("delta32","delta64","copy31"):
        net=new_model(mode)
        path=OUT/f"{mode}.npz"
        with np.load(path,allow_pickle=False) as saved:
            net.load_state_dict({k:torch.tensor(saved[k]) for k in saved.files})
        scores=eval_panel(net,panel_rows)
        rows.append({"mode":mode,"weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"held":scores})
    spans = {}
    for name, panels in (("same_length",panel_rows),("long_seen",long_seen),("held",long_held)):
        possible=count=0
        for rr in panels.values():
            for case,s in rr:
                p=set(prompt(case,s))
                count+=len(case.result)
                possible+=sum(x in p for x in case.result)
        spans[name]={"answer_bytes":count,"present_in_prefix":possible}
    doc={"seed":seed,"training_distinct_calls_including_support":len(used),
         "held_query_calls":len(held),"held_query_digest":digest(panel_rows),"rows":rows,
         "pointer_vocabulary_support":spans,"training_updates":0}
    (OUT/"diagnostic.json").write_text(json.dumps(doc,indent=2)+"\n")
    print({r["mode"]:sum(p["model"]["exact"] for p in r["held"].values()) for r in rows},spans)


if __name__=="__main__":
    main()
