"""Replay frozen learned scope weights through both routers on held quads."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.compact_frame_route import CompactFrameRouter
from experiments.scope_structural_generalization.run import (
    FrameRouter,
    evaluate,
    frozen,
    test_quads,
)

OUT = Path(__file__).parent


def main():
    torch.set_num_threads(1)
    cell, sha = frozen()
    panels = [(d,n,[q for seed in (921701,921707) for q in test_quads(seed,d,n,16)[0]])
              for d,n in ((4,8),(8,16),(12,16))]
    rows = []
    for seed in (1811,1823,1831):
        path=OUT.parent/"scope_structural_generalization"/f"{seed}_1.npz"
        old,new=FrameRouter(True),CompactFrameRouter(True)
        with np.load(path) as weights:
            state={k:torch.from_numpy(weights[k]) for k in weights.files}
        old.load_state_dict(state)
        new.load_state_dict(state)
        for depth,names,cases in panels:
            for hard in (False,True):
                a,records=evaluate(old,cell,cases,depth,names,hard)
                b,new_records=evaluate(new,cell,cases,depth,names,hard)
                assert a==b and records==new_records
                rows.append({"seed":seed,"depth":depth,"names":names,"hard":hard,
                             "quads":len(cases),"exact_replay":True,"metrics":a,
                             "weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                             "records":records})
                print(seed,depth,hard,a["exact"],a["strict"],flush=True)
    raw=gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    (OUT/"replay_evidence.json.gz").write_bytes(raw)
    (OUT/"replay.json").write_text(json.dumps({
        "cell_sha256":sha,"actual_free_calls":sum(4*r["quads"]*4 for r in rows),
        "actual_router_outputs":sum(4*r["quads"]*2 for r in rows),
        "evidence_sha256":hashlib.sha256(raw).hexdigest(),
        "rows":[{k:v for k,v in r.items() if k!="records"} for r in rows]
    },indent=2)+"\n")


if __name__=="__main__":
    main()
