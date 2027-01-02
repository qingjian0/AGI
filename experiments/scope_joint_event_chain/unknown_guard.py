"""Frozen prefix gate: conservative defaults for unobserved byte categories."""
import gzip
import json

import torch

from experiments.learned_frame_boundary.run import Gate, train_data
from experiments.scope_factorized_memory.run import FactorizedNet, frozen
from experiments.scope_joint_event_chain.run import OUT, data, evaluate, load
from experiments.scope_joint_event_chain.uppercase import data as upper_data
from experiments.scope_structural_generalization.run import FrameRouter


def conservative_guard(gate, known):
    """Reject unseen byte categories for an otherwise frozen prefix gate."""
    if any(type(v) is not int or not 0 <= v < 256 for v in known):
        raise ValueError("invalid observed byte category")
    unknown=[i for i in range(256) if i not in known]
    with torch.no_grad():
        gate.logits[unknown]=-10
    return unknown


def main():
    torch.set_num_threads(1)
    ar=frozen();upper=upper_data();lower=data()["variable"]
    rows=[]
    for seed in (1823,1831):
        root=OUT.parent
        g=load(Gate(True),root/"learned_frame_boundary"/f"{seed}_1.npz")
        known=set().union(*(set(line) for line in train_data(seed)))
        unknown=conservative_guard(g,known)
        l=load(FactorizedNet(),root/"learned_call_event"/f"{seed}_1.npz")
        fr=load(FrameRouter(True),root/"scope_structural_generalization"/f"{seed}_1.npz")
        arms={a:evaluate(c,g,l,fr,ar,"joint_learned") for a,c in (("upper",upper),("lower",lower))}
        print(seed,len(unknown),{k:(v["exact"],v["strict"]) for k,v in arms.items()},flush=True)
        rows.append({"seed":seed,"known_bytes":sorted(known),"unknown_count":len(unknown),"arms":arms})
    (OUT/"guard_evidence.json.gz").write_bytes(gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0))
    for row in rows:
        for a in row["arms"].values():
            a.pop("outputs");a.pop("pairs")
    (OUT/"guard_results.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
