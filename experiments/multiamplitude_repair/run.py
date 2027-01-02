"""Independent same-observation stress test of the manual local-state policy."""
import json
from pathlib import Path

import numpy as np

from agi_ai.residual_evidence import ResidualEvidence
from experiments.binding_execution.local_state import NEAR, POW, VALID, P, fit, infer
from experiments.binding_execution.repair import BUDGET, draw, mask

SEEDS = (9711, 9713, 9719, 9721, 9733)


def world(rng, kind):
    a = mask(draw(rng, "rect"), P)
    b = mask(draw(rng, "rect"), P)
    truth = a.astype(int)*int(rng.choice([2, 5, 9]))
    if kind == "dual":
        truth[b] = -int(rng.choice([1, 4, 8]))
    elif kind == "ring":
        truth = (np.abs(P-rng.integers(-6, 7, 2)).max(1)==3)*7
    elif kind == "tiny":
        truth = mask(draw(rng, "tiny"), P)*(-4)
    elif kind == "clean":
        truth[:] = 0
    return truth


def evaluate(seed):
    order, prob = fit(seed+51000)
    rng = np.random.default_rng(seed+980000)
    totals = {}
    for kind in ("rect", "dual", "ring", "tiny", "clean"):
        for _ in range(64):
            truth = world(rng, kind)
            observations = {}

            def observe(i, observations=observations, truth=truth):
                assert i not in observations
                observations[i] = int(truth[i])
                return observations[i]

            manual, seen = infer(observe, order, prob, "joint")
            assert len(observations) == seen.sum() == BUDGET
            state = np.zeros(len(P), int)
            ev = ResidualEvidence(21, 21)
            cache = np.zeros(len(P), int)
            for i, value in observations.items():
                cache[i] = value
                ev.observe(tuple(map(int, P[i]+10)), value)
                ids = VALID[i]
                state[NEAR[i, ids]] += POW[::-1][ids]*(1+int(bool(value)))
            amp = next((v for v in reversed(tuple(observations.values())) if v), 0)
            old = cache.copy()
            old[~seen] = amp*(prob[state[~seen]] >= .5)
            assert np.array_equal(old, manual)
            estimates = {"cache": cache, "global50": old}
            for threshold in (.5, .98):
                local = cache.copy()
                global_ = cache.copy()
                global_[~seen] = amp*(prob[state[~seen]] >= threshold)
                for i in np.flatnonzero((~seen)&(prob[state]>=threshold)):
                    estimate = ev.propose(tuple(map(int, P[i]+10)))
                    if estimate is not None:
                        local[i] = estimate
                estimates[f"local{int(threshold*100)}"] = local
                estimates[f"global{int(threshold*100)}"] = global_
            for name, pred in estimates.items():
                assert np.array_equal(pred[seen], truth[seen])
                bad = pred != truth
                unobserved_guess = (~seen)&(pred!=0)
                row = np.array([1, int(not bad.any()), bad.sum(), (bad&(truth==0)).sum(),
                                (bad&(truth!=0)&(pred!=0)).sum(),
                                unobserved_guess.sum(), (bad&unobserved_guess).sum(),
                                ((truth!=0)&(pred==0)).sum(), len(observations)], int)
                key = kind+"/"+name
                totals[key] = totals.get(key, np.zeros(len(row), int)) + row
    return {k: v.tolist() for k,v in totals.items()}


def main():
    rows = {str(s): evaluate(s) for s in SEEDS}
    totals = {k: np.sum([r[k] for r in rows.values()], axis=0).tolist()
              for k in next(iter(rows.values()))}
    result = {"fields": ["worlds", "exact", "errors", "false_nonzero", "wrong_amplitude",
                          "unobserved_nonzero_guesses", "wrong_guesses", "missed_change",
                          "query_budget"], "seeds": SEEDS, "totals": totals, "per_seed": rows,
                  "scope": "same 72 actual observations for all readout arms; no gradient update"}
    output = Path(__file__).with_name("results.json")
    output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    for k,v in totals.items():
        print(k,v)


if __name__ == "__main__":
    main()
