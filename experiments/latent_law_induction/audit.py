"""Swap inference rule on frozen learned experts; measure mode effect."""
import json
from pathlib import Path

import numpy as np
import torch

from experiments.latent_law_induction.run import LawBank, evaluate

OUT = Path(__file__).parent


def main():
    torch.set_num_threads(1)
    results = json.loads((OUT/"results.json").read_text())
    rows = []
    for row in results:
        seed, arm = row["seed"],row["arm"]
        model = LawBank()
        with np.load(OUT/f"{seed}_{arm}.npz") as data:
            model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
        test_hash, original = evaluate(model,seed,arm=="persistent")
        assert test_hash == row["test_hash"] and original == row["panels"]
        changed_hash, changed = evaluate(model,seed,arm!="persistent")
        assert changed_hash == test_hash
        rows.append({"seed":seed,"trained_arm":arm,"test_hash":test_hash,
                     "counterfactual_panels":changed})
    (OUT/"audit.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__ == "__main__":
    main()
