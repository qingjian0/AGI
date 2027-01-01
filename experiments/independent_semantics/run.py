"""Evaluate checkpoints on source-plus-call tasks not used by joint training."""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from agi_ai.independent_semantics import evaluate_semantics
from agi_ai.unified_sequence import UnifiedSequence


def main():
    torch.set_num_threads(1)
    output = Path(__file__).with_name("results.json")
    rows = {}
    base = Path("experiments/unified_sequence")
    for mode in ("random","gru_joint","delta_joint","delta_language"):
        path = base / f"{mode}.npz"
        torch.manual_seed(733)
        model = UnifiedSequence(width=32, memory=mode != "gru_joint")
        if mode != "random":
            for _ in range(120):
                if path.exists():
                    break
                time.sleep(1)
            if not path.exists():
                continue
            with np.load(path) as weights:
                model.load_state_dict({k: torch.tensor(weights[k]) for k in weights.files})
        row = evaluate_semantics(model, seed=20270102, pairs=16, batch=16)
        rows[mode] = {"checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                      if mode != "random" else None, "families": row}
        output.write_text(json.dumps({"device":"CPU","python":platform.python_version(),
                                     "torch":torch.__version__,"width":32,
                                     "seed":20270102,"rows":rows},indent=2)+"\n")
        print(mode, json.dumps({k:{x:y for x,y in v.items() if x!="cases"}
                                for k,v in row.items()}),flush=True)


if __name__ == "__main__":
    main()
