"""Matched AutoWriter joint-learning continuation on separate CPython modules."""
import copy
import hashlib
import json
import platform
import sysconfig
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.auto_writer import AutoWriter
from agi_ai.core import graph, rules
from agi_ai.real_joint_recovery import RetentionWeight
from experiments.partitioned_core.run import loss

OUT = Path(__file__).parent
OLD = ("ast", "argparse", "pathlib", "textwrap")
NEW = ("calendar", "statistics", "difflib", "configparser")
HELD = ("csv", "ipaddress", "pprint", "tokenize")


def corpus():
    root = Path(sysconfig.get_path("stdlib"))
    docs = {k: (root / (k + ".py")).read_bytes() for k in OLD + NEW + HELD}
    seen = {docs[k][i:i+10] for k in OLD + NEW for i in range(len(docs[k])-10)}
    def windows(names):
        return torch.cat([
            torch.frombuffer(bytearray(docs[k]), dtype=torch.uint8).unfold(0, 11, 1)
            for k in names
        ])
    held = {}
    for k in HELD:
        raw = docs[k]
        indices = [i for i in range(len(raw)-10) if raw[i:i+10] not in seen]
        g = torch.Generator().manual_seed(4000)
        select = torch.randperm(len(indices), generator=g)[:2048]
        held[k] = torch.tensor([list(raw[indices[j]:indices[j]+11]) for j in select.tolist()])
    return windows(OLD), windows(NEW), held, {
        k: hashlib.sha256(v).hexdigest() for k, v in docs.items()
    }


def batch(old, new, warm):
    old_n = 64 if warm else 16
    a = old[torch.randint(len(old), (old_n,))].long()
    b = new[torch.randint(len(new), (48,))].long()
    edges, nodes, k = graph(64, 3)
    pos = torch.randint(4, (64,))
    ix = torch.arange(64)
    g = edges, nodes[ix, pos], k, nodes[ix, (pos+1).clamp_max(3)], (pos == 3).float()
    return a, b, g, rules(64)


@torch.no_grad()
def eval_model(m, held, seed):
    from experiments.stdlib_joint.run import score
    m.eval()
    result = score(m, held, seed)
    m.train()
    return result


def mean(values):
    return sum(values)/len(values)


def main():
    torch.set_num_threads(1)
    old, new, held, hashes = corpus()
    rows = []
    updates = 0
    for seed in (121, 131, 141):
        torch.manual_seed(seed)
        m = AutoWriter(24)
        opt = torch.optim.Adam(m.parameters(), lr=.01)
        torch.manual_seed(seed+10000)
        warm_curve = []
        for _ in range(120):
            a, _, g, r = batch(old, new, True)
            l = loss(m, 0, a)
            total = l + loss(m, 1, g) + loss(m, 2, r)
            opt.zero_grad(set_to_none=True)
            total.backward()
            opt.step()
            updates += 1
            warm_curve.append(float(l.detach()))
        warm_eval = eval_model(m, held, seed)
        weight_state = copy.deepcopy(m.state_dict())
        opt_state = copy.deepcopy(opt.state_dict())
        target = mean(warm_curve[-24:]) * 1.03
        torch.manual_seed(seed+20000)
        schedule = [batch(old, new, False) for _ in range(120)]
        for mode in ("matched_joint", "fixed_old", "feedback_old"):
            m.load_state_dict(weight_state)
            opt.load_state_dict(copy.deepcopy(opt_state))
            controller = RetentionWeight(target)
            curve = []
            start = perf_counter()
            for step, (a,b,g,r) in enumerate(schedule):
                la, lb = loss(m, 0, a), loss(m, 0, b)
                lg, lr = loss(m, 1, g), loss(m, 2, r)
                old_w = .25 if mode == "matched_joint" else 1.0 if mode == "fixed_old" else controller.observe(float(la.detach()))
                total = old_w * la + .75 * lb + lg + lr
                opt.zero_grad(set_to_none=True)
                total.backward()
                opt.step()
                updates += 1
                if (step+1)%20 == 0:
                    curve.append([step+1,old_w,float(la.detach()),float(lb.detach()),
                                  float(lg.detach()),float(lr.detach())])
            elapsed = perf_counter() - start
            result = eval_model(m, held, seed)
            row = {"seed": seed, "mode": mode, "warm": warm_eval,
                   "target_old_training_ce": target, "curve": curve,
                   "seconds": elapsed, **result}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if seed == 121:
                p = OUT / (mode+".npz")
                np.savez_compressed(p, **{k:v.detach().numpy() for k,v in m.state_dict().items()})
                reload = AutoWriter(24)
                with np.load(p) as weights:
                    reload.load_state_dict({k:torch.tensor(weights[k]) for k in weights.files})
                assert eval_model(reload, held, seed) == result
    result = {"seed_count":3,"actual_adam_updates":updates,"warm_steps":120,
              "steps_per_arm":120,"parameters":sum(p.numel() for p in m.parameters()),
              "python":platform.python_version(),"torch":torch.__version__,"source_hashes":hashes,
              "train_windows":{"old":len(old),"new":len(new)},
              "held_counts":{k:len(v) for k,v in held.items()},"rows":rows}
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
