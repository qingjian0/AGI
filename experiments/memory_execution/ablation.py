"""Frozen-checkpoint intervention on the query feedback path."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.memory_execution.model import ExecutionMemory
from experiments.memory_execution.run import evaluate, pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    record = json.loads((args.out/"results.json").read_text())
    panels, forbidden = {}, set()
    for i, split in enumerate(("seen", "composition", "depth3", "api")):
        panels[split] = pairs(random.Random(906+i),split,24,forbidden)
        forbidden.update(p.prompt() for p in panels[split])
    data=[]
    for row in record["rows"]:
        file=args.out/row["weight"]
        assert hashlib.sha256(file.read_bytes()).hexdigest()==row["weight_sha256"]
        model=ExecutionMemory(adaptive=row["adaptive"])
        with np.load(file,allow_pickle=False) as saved:
            model.load_state_dict({k:torch.from_numpy(saved[k]) for k in saved.files})
        native={name:evaluate(model,panel) for name,panel in panels.items()}
        assert all(native[k]==row["panels"][k] for k in panels)
        model.adaptive=not row["adaptive"]
        swapped={name:evaluate(model,panel) for name,panel in panels.items()}
        data.append({"seed":row["seed"],"trained_adaptive":row["adaptive"],
                     "native":{k:{j:v[j] for j in ("exact","both","bpb")} for k,v in native.items()},
                     "swapped":{k:{j:v[j] for j in ("exact","both","bpb")} for k,v in swapped.items()}})
    (args.out/"ablation.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(data)


if __name__=="__main__":
    main()
