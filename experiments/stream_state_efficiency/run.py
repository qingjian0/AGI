"""Fresh-process matched actual structured-event optimizer steps."""
import argparse
import gzip
import json
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from agi_ai.compact_frame_route import CompactFrameRouter
from experiments.scope_structural_generalization.run import (
    FrameRouter,
    objective,
    plan,
    tensor_batch,
    variants,
)

OUT = Path(__file__).parent
STEPS = 8


def workload(seed, depth, names):
    # Fresh complete causal variants, no observed test examples used to train.
    rng = random.Random(seed)
    rows = [v for _ in range(2) for v in variants(*plan(rng, depth, names))]
    return tensor_batch(rows, names, depth)


def worker(depth, names, mode):
    torch.set_num_threads(1)
    with np.load(OUT.parent/"scope_structural_generalization"/"1823_1.npz") as w:
        weights = {k:torch.from_numpy(w[k]) for k in w.files}
    m = (FrameRouter if mode=="dense" else CompactFrameRouter)(True)
    m.load_state_dict(weights)
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    durations=[]; losses=[]; preds=[]; saved=[]; grads=[]
    initial_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for step in range(STEPS):
        ev, y, slots, n, f, _ = workload(58180+step, depth, names)
        count=[0]
        def pack(t,count=count):
            count[0]+=t.numel()*t.element_size()
            return t
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            p=m(ev,slots,n,f)
            loss=objective(p,y)
            loss.backward()
        g=m.score.grad.detach().clone()
        opt.step()
        durations.append(time.perf_counter()-start)
        losses.append(float(loss.detach()))
        preds.append(p.argmax(-1).tolist())
        grads.append(g.tolist()); saved.append(count[0])
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    evaluated=[]
    with torch.no_grad():
        for i in range(4):
            ev,y,slots,n,f,_=workload(78101+i,depth,names)
            p=m(ev,slots,n,f)
            evaluated.append({"pointer_exact":int((p.argmax(-1)==y).all(1).sum()),
                              "probs":p.tolist(),"target":y.tolist()})
    return {"depth":depth,"names":names,"mode":mode,"updates":STEPS,
            "episodes":STEPS*8,"losses":losses,"preds":preds,"gradients":grads,
            "saved_bytes":saved,"seconds":durations,"median_seconds":statistics.median(durations),
            "start_rss_kib":initial_rss,"peak_rss_kib":peak,"weight":m.score.detach().tolist(),
            "held":evaluated}


def write(rows):
    raw=gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    (OUT/"training_evidence.json.gz").write_bytes(raw)
    summary=[{"parity":r["parity"],"arms":{
        mode:{k:v for k,v in row.items() if k not in ("held","preds","gradients")}
        for mode,row in r["arms"].items()}} for r in rows]
    (OUT/"results.json").write_text(json.dumps(summary,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker",nargs=3)
    args=p.parse_args()
    if args.worker:
        d,n,m=args.worker
        print(json.dumps(worker(int(d),int(n),m)))
        return
    rows=[]
    for depth,names in ((8,16),(16,32)):
        arms={}
        for mode in ("dense","compact"):
            cmd=[sys.executable,"-m","experiments.stream_state_efficiency.run","--worker",
                 str(depth),str(names),mode]
            row=json.loads(subprocess.check_output(cmd,text=True))
            arms[mode]=row
            print(depth,names,mode,row["median_seconds"],row["peak_rss_kib"],
                  statistics.median(row["saved_bytes"]),flush=True)
        a,b=arms["dense"],arms["compact"]
        metrics={"argmax_equal":a["preds"]==b["preds"],
                 "loss_max":float(np.max(np.abs(np.asarray(a["losses"])-b["losses"]))),
                 "grad_max":float(np.max(np.abs(np.asarray(a["gradients"])-b["gradients"]))),
                 "params_max":float(np.max(np.abs(np.asarray(a["weight"])-b["weight"]))),
                 "held_max":max(float(np.max(np.abs(np.asarray(x["probs"])-y["probs"])))
                                for x,y in zip(a["held"],b["held"],strict=True))}
        assert metrics["argmax_equal"] and metrics["held_max"]<1e-5 and metrics["grad_max"]<1e-5
        rows.append({"arms":arms,"parity":metrics})
        write(rows)
        print(metrics,flush=True)


if __name__=="__main__":
    main()
