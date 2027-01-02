"""Matched budget independent exploration allocation for disconnected changes."""
import json
from pathlib import Path

import numpy as np

from experiments.binding_execution.local_state import NEAR, POW, VALID, P, fit, infer
from experiments.binding_execution.repair import BUDGET
from experiments.multiamplitude_repair.run import SEEDS, world


def query(truth, order, prob, reserve):
    state = np.zeros(len(P), int)
    seen = np.zeros(len(P), bool)
    values = np.zeros(len(P), int)
    rank = np.full(len(P), -1)
    rank[order] = np.arange(BUDGET, 0, -1)
    distance = np.full(len(P), 10000)
    for step in range(BUDGET):
        if not values.any():
            j = next(i for i in order if not seen[i])
        elif step % reserve == 0:
            # Explore a point far from every existing observation. No true residual
            # used except through the observed values above.
            j = int(np.argmax(np.where(seen, -1, distance+rank*1e-6)))
        else:
            j = int(np.argmax(np.where(seen, -1, prob[state]+rank*1e-10)))
        seen[j] = True
        v = int(truth[j])
        values[j] = v
        ids = VALID[j]
        state[NEAR[j, ids]] += POW[::-1][ids]*(1+int(bool(v)))
        distance = np.minimum(distance, ((P-P[j])**2).sum(1))
    return values, seen


def main():
    totals = {}
    runs = {}
    for seed in SEEDS:
        order,prob = fit(seed+51000)
        rng = np.random.default_rng(870000+seed)
        rows = {}
        for kind in ("rect", "dual", "ring", "tiny", "clean"):
            for _ in range(64):
                truth = world(rng,kind)
                bare,seen = infer(truth.__getitem__,order,prob,"memory")
                arms = {"original": (bare,seen)}
                for reserve in (4,8):
                    arms[f"explore{reserve}"] = query(truth,order,prob,reserve)
                for name,(pred,observed) in arms.items():
                    assert observed.sum()==BUDGET
                    assert np.array_equal(pred[observed],truth[observed])
                    total = np.count_nonzero(truth)
                    found = np.count_nonzero(pred)
                    all_amplitudes = set(truth[truth!=0]) == set(pred[pred!=0])
                    row = np.array([1, found, total, int(found==total), int(all_amplitudes),
                                    int(np.any(pred)), BUDGET], int)
                    k = kind+"/"+name
                    rows[k] = rows.get(k,np.zeros(len(row),int))+row
        runs[str(seed)] = {k:v.tolist() for k,v in rows.items()}
        for k,v in rows.items():
            totals[k] = totals.get(k,np.zeros(len(v),int))+v
    result = {"fields": ["worlds","changed_observed","true_changed","all_cells_exact",
                          "all_amplitudes_detected","any_detected","queries"],
                  "per_seed": runs, "totals": {k:v.tolist() for k,v in totals.items()}}
    Path(__file__).with_name("explore.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    for k,v in totals.items():
        print(k,v.tolist())


if __name__ == "__main__":
    main()
