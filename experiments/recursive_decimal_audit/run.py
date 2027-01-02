"""Independent arithmetic composition: feed predicted values back, not targets."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_computation import DecimalTransducer

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1583, 1597, 1601)
DEPTHS = (1, 4, 16, 64)


def cases(seed, depth, family):
    rng = random.Random(seed+depth*101+(family=="borrow")*999)
    worlds = []
    for _ in range(32):
        if family == "borrow":
            base = 10**rng.randrange(12, 33)
            terms = [rng.randrange(1, 10**5) for _ in range(depth)]
            start = base
        else:
            terms = [rng.randrange(1, 10**rng.randrange(1, 30)) for _ in range(depth)]
            start = sum(terms)+rng.randrange(0,10**12)
        truth = start
        targets = []
        for t in terms:
            truth -= t
            assert truth >= 0
            targets.append(str(truth).encode()+b"\n")
        worlds.append((str(start).encode(), [str(t).encode() for t in terms], targets))
    return worlds


def evaluate(m, worlds, depth):
    state = [w[0] for w in worlds]
    alive = [True]*len(worlds)
    strict = [True]*len(worlds)
    correct = []
    attempted = 0
    for k in range(depth):
        ids = [i for i,a in enumerate(alive) if a]
        prompt = [b"carry="+state[i]+b"\nnext="+worlds[i][1][k]+b"\ncarry-next => "
                  for i in ids]
        attempted += len(prompt)
        outputs = m.generate(prompt,limit=64)
        got = [False]*len(worlds)
        for i,pred in zip(ids,outputs,strict=True):
            got[i] = pred == worlds[i][2][k]
            if pred.endswith(b"\n") and pred[:-1].isdigit():
                state[i] = pred[:-1]
            else:
                alive[i] = False
        strict = [a and b for a,b in zip(strict,got,strict=True)]
        correct.append(sum(got))
    return {"worlds":len(worlds), "actual_prompt_calls":attempted, "strict_all_intermediate":sum(strict),
            "final_exact":correct[-1], "actual_intermediate_correct":correct,
            "completed_without_invalid":sum(alive)}


def main():
    torch.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        for recurrent,anchor in ((True,True),(True,False),(False,True)):
            net = DecimalTransducer(recurrent,terminal_anchor=anchor)
            path = ROOT/"causal_computation"/f"{seed}_{int(recurrent)}{'_anchor' if anchor else ''}.npz"
            with np.load(path) as weight:
                net.load_state_dict({k:torch.from_numpy(weight[k]) for k in weight.files})
            for family in ("borrow","random"):
                for depth in DEPTHS:
                    score = evaluate(net,cases(82019,depth,family),depth)
                    rows.append({"seed":seed,"recurrent":recurrent,"anchor":anchor,
                                 "family":family,"depth":depth,**score})
                    print(seed,recurrent,anchor,family,depth,score["strict_all_intermediate"],score["final_exact"])
    Path(__file__).with_name("results.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__ == "__main__":
    main()
