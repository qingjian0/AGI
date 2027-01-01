"""Independent observed-transition geometry readout from saved weights."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.sequence_data import SequenceData
from agi_ai.structural_objective import forward_with_state, observed_prefix, transition_geometry
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import TASKS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    result = json.loads((args.out / "results.json").read_text())
    torch.set_num_threads(1)
    data = SequenceData(seed=90051, context=result["context"])
    batches = {t: [data.batch(t, split="held", batch_size=16,
                              rng=random.Random(91051+i*100+j)) for j in range(8)]
               for i, t in enumerate(TASKS)}
    rows = {}
    for mode in ("baseline", "geometry", "shuffled"):
        model = UnifiedSequence(width=result["width"], memory=True)
        with np.load(args.out / f"{mode}.npz") as w:
            model.load_state_dict({k: torch.tensor(w[k]) for k in w.files})
        model.eval()
        rows[mode] = {}
        with torch.no_grad():
            for task, bs in batches.items():
                values, counts = [], []
                corrupt_values = []
                for x, _, mask in bs:
                    obs = observed_prefix(mask, language=task == "language")
                    _, h = forward_with_state(model, x, obs)
                    loss, n = transition_geometry(h, x, obs)
                    corrupt, _ = transition_geometry(h, x, obs, corrupt=True)
                    values.append(float(loss))
                    counts.append(list(n))
                    corrupt_values.append(float(corrupt))
                rows[mode][task] = {"true_geometry_loss": sum(values)/len(values),
                                    "shuffled_geometry_loss": sum(corrupt_values)/len(values),
                                    "pair_counts": counts}
    (args.out / "geometry_diagnostic.json").write_text(json.dumps(rows, indent=2)+"\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
