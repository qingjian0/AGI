"""Frozen chronology ablation with unchanged held inputs."""
from __future__ import annotations

import json

import numpy as np
import torch

from experiments.relational_observation.run import OUT, Address, score


def main():
    torch.set_num_threads(1)
    result = []
    for seed in (1161, 1163, 1171):
        torch.manual_seed(seed)
        model = Address()
        arm = {"seed": seed, "initial": {}, "frozen": {}, "ablated": {}}
        for n, depth, counter in ((6, 1, False), (10, 8, False), (10, 1, True)):
            key = f"n{n}_d{depth}_counter{counter}"
            eval_seed = seed+20000+n if counter else seed+10000+n*100+depth
            arm["initial"][key] = score(model, eval_seed, n, depth, True, True, counter)
        with np.load(OUT/f"weights_{seed}_1.npz", allow_pickle=False) as f:
            model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
        for n, depth, counter in ((6, 1, False), (10, 8, False), (10, 1, True)):
            key = f"n{n}_d{depth}_counter{counter}"
            eval_seed = seed+20000+n if counter else seed+10000+n*100+depth
            arm["frozen"][key] = score(model, eval_seed, n, depth, True, True, counter)
            arm["ablated"][key] = score(model, eval_seed, n, depth, True, False, counter)
        result.append(arm)
    (OUT/"audit.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
