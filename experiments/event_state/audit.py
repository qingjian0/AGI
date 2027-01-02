"""Same-panel threshold diagnostic and learned retention analysis; no updates."""
import json
import random

import numpy as np
import torch

from experiments.event_state.run import OUT, PARENT, SEEDS, EvidenceState, features, pack
from experiments.experience_structure.run import EventSequence, counterfactual, episode
from experiments.experience_structure.threshold import evaluate, threshold


def load(model, path):
    with np.load(path, allow_pickle=False) as w:
        model.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    return model.eval()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    result = []
    for seed in SEEDS:
        frozen = load(EventSequence(content=True), PARENT/f"{seed}_content.npz")
        rng = random.Random(seed+700300)
        training = [episode(rng) for _ in range(2048)]
        tr = features(frozen, training)
        # Recover prequential natural-log units, excluding first-position sentinel.
        split = threshold(np.concatenate([v[1:, 0].numpy()*6 for v in tr]))
        rng = random.Random(seed+800300)
        panels = {k: [episode(rng, k) for _ in range(256)]
                  for k in ("train", "long", "many", "overlap")}
        originals = [episode(rng) for _ in range(128)]
        panels["paired"] = [r for row in originals for r in (row, counterfactual(row))]
        vals = {k: features(frozen, v) for k, v in panels.items()}
        baseline = {k: evaluate(rows, [v[1:,0].numpy()*6 for v in vals[k]], split)
                    for k, rows in panels.items()}
        pair = baseline["paired"]["correct_vector"]
        baseline["paired"]["both_correct"] = sum(a and b for a, b in zip(
            pair[::2], pair[1::2], strict=True))
        retentions = {}
        for arm in ("entropy", "surprise"):
            model = load(EvidenceState(), OUT/f"{seed}_{arm}.npz")
            x, valid, _ = pack(vals["long"], panels["long"], arm)
            keep = model.retention(model.features(x)).sigmoid()[valid]
            retentions[arm] = {"mean": keep.mean(0).tolist(),
                               "mean_gate_power40": keep.mean(0).pow(40).tolist()}
        result.append({"seed": seed, "split": split, "threshold_baseline": baseline,
                       "learned_retention": retentions})
        print(seed, {k: v["correct"] for k, v in baseline.items()},
              baseline["paired"]["both_correct"], flush=True)
    (OUT/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
