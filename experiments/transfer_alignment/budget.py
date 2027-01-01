"""Nested calibration budget study; all arms share tasks and evaluation."""
import json
from pathlib import Path

import numpy as np

from agi_ai.structural_transfer import adapt, learn_shared, ridge
from agi_ai.transfer_alignment import align_left
from experiments.structural_transfer.run import data


def run():
    rows = []
    d, rank = 12, 4
    for seed in (13, 29, 47, 71, 101):
        rng = np.random.default_rng(seed + 1000)
        family = np.linalg.qr(rng.normal(size=(d*d, rank)))[0]
        sources = []
        for _ in range(24):
            x, y, _ = data(rng, 384, family @ rng.normal(size=rank), d, .1)
            sources.append((x, y))
        source, _ = learn_shared(sources, rank)
        perm = rng.permutation(d)
        shifted = family.reshape(d, d, rank)[perm].reshape(family.shape)
        calibration = []
        for _ in range(16):
            x, y, _ = data(rng, 192, shifted @ rng.normal(size=rank), d, .1)
            calibration.append((x, y))
        evaluation = []
        for _ in range(24):
            law = shifted @ rng.normal(size=rank)
            x, y, _ = data(rng, 32, law, d, .1)
            xt, _, yt = data(rng, 256, law, d, 0)
            evaluation.append((x, y, xt, yt))
        for tasks in (4, 8, 16):
            for examples in (48, 96, 192):
                target, _ = learn_shared([(x[:examples], y[:examples])
                                          for x, y in calibration[:tasks]], rank)
                aligned, guess, error = align_left(source, target, d)
                scores = {}
                for tag, basis in (("raw", None), ("target", target), ("aligned", aligned)):
                    mses = []
                    for x, y, xt, yt in evaluation:
                        w = ridge(x, y) if basis is None else adapt(x, y, basis)
                        mses.append(float(np.mean((xt @ w - yt)**2)))
                    scores[tag] = float(np.mean(mses))
                rows.append({"seed": seed, "tasks": tasks, "examples": examples,
                             "correct": int((guess == perm).sum()), "projector_error": error,
                             **scores})
    (Path(__file__).parent / "budget_results.json").write_text(
        json.dumps(rows, indent=2) + "\n")
    for tasks in (4, 8, 16):
        for examples in (48, 96, 192):
            group = [r for r in rows if r["tasks"] == tasks and r["examples"] == examples]
            print(tasks, examples, sum(r["correct"] for r in group), {
                k: float(np.mean([r[k] for r in group])) for k in ("raw", "target", "aligned")})


if __name__ == "__main__":
    run()
