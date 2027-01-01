"""Paired equal-cost longitudinal independent audit experiment."""
import json

import numpy as np

from agi_ai.anchor_budget import sigmoid, target_probability
from agi_ai.drift_anchors import (
    change_probability,
    information_gain,
    initial,
    predict,
    source_probability,
    transition,
    update,
)

SEEDS = (13, 29, 47, 71, 101)
N, T, G, K = 300, 5, 6, 5
P = .12
BUDGET, COST_REF, COST_AUDIT = 36, 3, 6
METHODS = ("stationary_anchors", "dynamic_anchors", "fixed_audits", "adaptive_audits")


def run(seed, scenario):
    rng = np.random.default_rng(seed)
    shape = (N, T, G)
    truth = rng.random((*shape, K)) < .5
    c = np.zeros(shape, dtype=bool)
    d = np.zeros_like(c)
    c[:, 0] = rng.random((N, G)) < .3
    d[:, 0] = rng.random((N, G)) < .1
    hc, hd = ((0., 0.) if scenario == "stationary" else (.18, .12))
    for t in range(1, T):
        c[:, t] = c[:, t-1] ^ (rng.random((N, G)) < hc)
        d[:, t] = d[:, t-1] ^ (rng.random((N, G)) < hd)
    raw = truth ^ c[..., None]
    ballots = raw[..., None] ^ (rng.random((*raw.shape, 3)) < P)
    refs = (c ^ d)[..., None] ^ (rng.random((*shape, BUDGET//COST_REF)) < P)
    audits = (c ^ (d if scenario == "confounded_audits" else False))[..., None]
    audits = audits ^ (rng.random((*shape, BUDGET//COST_AUDIT)) < P)
    q = sigmoid((2*ballots.sum(-1)-3)*np.log((1-P)/P))
    rows = []
    for name in METHODS:
        # All four states retained even in stationarity baseline.
        kernel = transition(0., 0.) if name == "stationary_anchors" else transition(.18, .12)
        posterior = np.broadcast_to(initial(.3, .1), (N, G, 4)).copy()
        accept = wrong = correct = detected = false_alarm = actual_changes = no_changes = 0
        n_audits = 0
        brier = 0.
        for t in range(T):
            joint = predict(posterior, np.eye(4) if t == 0 else kernel)
            used_ref = np.zeros((N,G), dtype=int)
            used_audit = np.zeros((N,G), dtype=int)
            remaining = np.full(N, BUDGET)
            for _ in range(BUDGET//COST_REF):
                w = np.flatnonzero(remaining)
                if not w.size:
                    break
                if name == "adaptive_audits":
                    ref_gain = information_gain(joint[w], q[w,t], False, P)/COST_REF
                    audit_gain = information_gain(joint[w], q[w,t], True, P)/COST_AUDIT
                    audit_gain = np.where(remaining[w,None] >= COST_AUDIT, audit_gain, -1)
                    ga = audit_gain.argmax(axis=1)
                    gr = ref_gain.argmax(axis=1)
                    buy = audit_gain[np.arange(len(w)),ga] > ref_gain[np.arange(len(w)),gr]
                    g = np.where(buy, ga, gr)
                elif name == "fixed_audits":
                    buy = np.full(len(w), True)
                    g = used_audit[w].sum(axis=1) % G
                else:
                    buy = np.full(len(w), False)
                    g = used_ref[w].sum(axis=1) % G
                a, ag = w[buy], g[buy]
                b, bg = w[~buy], g[~buy]
                joint[a,ag] = update(joint[a,ag], audits[a,t,ag,used_audit[a,ag]], True, P)
                joint[b,bg] = update(joint[b,bg], refs[b,t,bg,used_ref[b,bg]], False, P)
                used_audit[a,ag] += 1
                used_ref[b,bg] += 1
                remaining[a] -= COST_AUDIT
                remaining[b] -= COST_REF
            assert np.all(remaining == 0)
            assert np.all(used_audit.sum(1)*COST_AUDIT+used_ref.sum(1)*COST_REF == BUDGET)
            n_audits += int(used_audit.sum())
            prob = target_probability(q[:,t], source_probability(joint)[...,None])
            ok = (prob >= .5) == truth[:,t]
            selected = np.maximum(prob,1-prob) >= .9
            accept += int(selected.sum())
            wrong += int((selected & ~ok).sum())
            correct += int(ok.sum())
            brier += float(np.square(prob-truth[:,t]).sum())
            if t:
                changed = c[:,t] != c[:,t-1]
                predicted = change_probability(joint) >= .5
                actual_changes += int(changed.sum())
                no_changes += int((~changed).sum())
                detected += int((changed & predicted).sum())
                false_alarm += int((~changed & predicted).sum())
            posterior = joint.sum(axis=-2)
        rows.append({"seed":seed,"scenario":scenario,"method":name,
                     "worlds":N,"targets":int(truth.size),"spent_per_world":T*(G*K*3+BUDGET),
                     "correct":correct,"accepted":accept,"wrong":wrong,"brier_sum":brier,
                     "audits":n_audits,"actual_changes":actual_changes,"detected":detected,
                     "no_changes":no_changes,"false_alarm":false_alarm})
    return rows


if __name__ == "__main__":
    rows = [row for s in SEEDS for scenario in ("stationary","drift","confounded_audits")
            for row in run(s,scenario)]
    print(json.dumps(rows, indent=2))
