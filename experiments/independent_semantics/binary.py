"""Binary-format counterpart of the independent outcome challenge."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.independent_semantics import evaluate_binary
from agi_ai.unified_sequence import UnifiedSequence


def main():
    torch.set_num_threads(1)
    output = Path(__file__).with_name("binary.json")
    rows = {}
    for mode in ("random", "gru_joint", "delta_joint", "delta_language"):
        path = Path("experiments/unified_sequence") / f"{mode}.npz"
        torch.manual_seed(733)
        model = UnifiedSequence(width=32,memory=mode!="gru_joint")
        if mode != "random":
            with np.load(path) as data:
                model.load_state_dict({k:torch.tensor(data[k]) for k in data.files})
        rows[mode] = {"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest()
                      if mode!="random" else None,
                      "metrics":evaluate_binary(model,seed=20270102,pairs=16,batch=16)}
        print(mode, json.dumps(rows[mode]),flush=True)
    output.write_text(json.dumps(rows,indent=2)+"\n")


if __name__ == "__main__":
    main()
