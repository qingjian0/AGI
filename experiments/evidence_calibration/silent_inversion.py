"""Exact paired regression for unidentifiable all-source semantic inversion."""
import hashlib
import json
from fractions import Fraction
from math import comb

from agi_ai.evidence_calibration import EvidenceCalibration
from agi_ai.numeric_cognition import Candidate, Evidence, Mapping, Observation, Query


def paired_worlds():
    channels = tuple(f"source{i}" for i in range(5))
    maps = (Mapping(b"01", (0, 1)), Mapping(b"01", (1, 0)))
    candidates = tuple(Candidate(m, 0, 0) for m in maps)
    q = Query("+", ord("0"), ord("0"), 0)
    assert maps[0].predict(q) != maps[1].predict(q)
    rows = tuple((a,) * 3 + (b, c)
                 for a in (True, True, True, True, False)
                 for b in (True, True, True, True, False)
                 for c in (True, True, True, True, False))
    model = EvidenceCalibration.fit(channels, rows)
    visible = []
    truth = []
    for vote in (0, 1):
        for i in range(5):
            visible.append(tuple(Evidence(c, Observation(q, *maps[vote].predict(q)))
                                 for c in channels))
            truth.append(vote if i < 4 else 1 - vote)
    return model, candidates, tuple(visible), tuple(truth)


def exact_anchor():
    healthy = Fraction(4, 5) * Fraction(9, 10) + Fraction(1, 5) * Fraction(1, 10)
    inverted = 1 - healthy
    queries, delay = 21, 3
    error = sum(comb(queries, k) * healthy**k * inverted**(queries-k)
                for k in range(queries//2 + 1))
    return {"healthy_agreement": float(healthy), "inverted_agreement": float(inverted),
            "copied_anchor_agreement": [1.0, 1.0],
            "verification_queries": queries, "label_delay_ticks": delay,
            "decision_tick": queries + delay,
            "false_alarm_probability": float(error),
            "detection_probability": float(1-error),
            "copied_anchor_false_alarm": 0.0, "copied_anchor_detection": 0.0}


def run():
    model, candidates, evidence, truth = paired_worlds()
    opposite = tuple(1-y for y in truth)
    # Same evidence object and metadata in the two worlds; only hidden labels differ.
    trace = repr(evidence).encode("ascii")
    trace2 = repr(tuple(tuple(row) for row in evidence)).encode("ascii")
    assert trace == trace2
    metrics = {}
    for threshold in (.51, .9):
        for independent in (False, True):
            predictions = [model.select(candidates, row, confidence=threshold,
                                        independent=independent) for row in evidence]
            second = [model.select(candidates, row, confidence=threshold,
                                   independent=independent) for row in evidence]
            assert predictions == second
            n = sum(p is not None for p in predictions)
            wrong1 = sum(p is not None and p != candidates[y].mapping
                         for p, y in zip(predictions, truth, strict=True))
            wrong2 = sum(p is not None and p != candidates[y].mapping
                         for p, y in zip(second, opposite, strict=True))
            assert wrong1 + wrong2 == n
            metrics[f"{'marginal' if independent else 'joint'}@{threshold}"] = {
                "coverage_both": n/len(truth),
                "error_per_episode": [wrong1/len(truth), wrong2/len(truth)],
                "conditional_wrong": [wrong1/n, wrong2/n] if n else None,
            }
    return {"paired_episodes_per_world": len(truth),
            "equal_visible_trace": trace == trace2,
            "trace_sha256": hashlib.sha256(trace).hexdigest(),
            "metrics": metrics, "anchor": exact_anchor()}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
