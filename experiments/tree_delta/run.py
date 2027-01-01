"""Matched full Adam update benchmark against already-accelerated block Core."""
import argparse
import hashlib
import json
import resource
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from agi_ai.block_delta import BlockDeltaCore
from agi_ai.tree_delta import TreeDeltaCore
from experiments.integrated_delta.run import evaluate, records, train_step


def factory(mode):
    return BlockDeltaCore(24,32) if mode=="block" else TreeDeltaCore(24,32,32)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--memory",choices=("tree","block"))
    parser.add_argument("--steps",type=int,default=12)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.memory:
        torch.manual_seed(13)
        m=factory(args.memory)
        opt=torch.optim.Adam(m.parameters(), lr=.003)
        data=records(10013,4096,48,3,8,"state.py")
        saved=0
        def pack(t):
            nonlocal saved
            saved += t.numel()*t.element_size()
            return t
        for rec in data[:2]:
            train_step(m,opt,rec)
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            train_step(m,opt,data[2])
        print(json.dumps({"mode":args.memory,"rss_peak_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          "saved_logical_bytes":saved}))
        return
    rows=[]
    for seed in (13,29,47):
        for length,depth in ((256,12),(1024,48),(4096,48)):
            data=records(seed+10000,length,depth,args.steps+1,8,"state.py")
            held=records(seed+20000,length,depth,4,8,"capacity.py")
            torch.manual_seed(seed)
            models=[factory(m) for m in ("block","tree")]
            models[1].load_state_dict(models[0].state_dict())
            opts=[torch.optim.Adam(m.parameters(),lr=.003) for m in models]
            times=[[],[]]
            traces=[[],[]]
            # Same first real Adam update outside timer, warms optimizer.
            for m,opt in zip(models,opts,strict=True):
                train_step(m,opt,data[0])
            for i,rec in enumerate(data[1:]):
                for j in ((0,1) if i%2==0 else (1,0)):
                    start=perf_counter()
                    value=train_step(models[j],opts[j],rec)
                    times[j].append(perf_counter()-start)
                    traces[j].append(value)
            held_a,held_b=(evaluate(m,held) for m in models)
            row={"seed":seed,"context":length,"chain_depth":depth,"steps":args.steps,
                 "warmup_adam_steps":1,"parameters":sum(p.numel() for p in models[0].parameters()),
                 "state_bytes":24*24*4,"block_seconds":sum(times[0]),"tree_seconds":sum(times[1]),
                 "speedup":sum(times[0])/sum(times[1]),"step_medians":[median(t) for t in times],
                 "step_seconds":times,"losses":traces,"block_held":held_a,"tree_held":held_b,
                 "max_loss_diff":max(abs(x-y) for x,y in zip(*traces,strict=True)),
                 "max_param_diff":max(float((x-y).detach().abs().max()) for x,y in
                                       zip(models[0].parameters(),models[1].parameters(),strict=True))}
            rows.append(row)
            print(json.dumps(row),flush=True)
    files=("src/agi_ai/tree_delta.py","src/agi_ai/block_delta.py","src/agi_ai/state.py",
           "src/agi_ai/capacity.py","experiments/integrated_delta/run.py")
    (Path(__file__).parent/"results.json").write_text(json.dumps({"rows":rows,"torch":torch.__version__,
        "hashes":{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}},indent=2)+"\n")
if __name__=="__main__":
    main()
