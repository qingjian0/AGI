"""Separate fixed-limit direct generation on three different stdlib modules."""
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.adaptive_cognition_training import CopySequence
from agi_ai.independent_semantics import make_pairs
from experiments.adaptive_cognition_training.run import eval_panel

OUT = Path(__file__).parent


def main():
    torch.set_num_threads(1)
    held = {f: [c for pair in pairs for c in pair]
            for f, pairs in make_pairs(seed=76629, pairs=3).items()}
    paths = [OUT.parent / "adaptive_cognition_training/copy31.npz", *sorted(OUT.glob("*.npz"))]
    results = {}
    for path in paths:
        model = CopySequence(31)
        with np.load(path) as w:
            model.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
        results[path.stem] = eval_panel(model, held, old=True, limit=24)
        (OUT / "independent.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
