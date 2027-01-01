"""Same joint Core task heads, delta versus compiled latest-read memory."""
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.core import Core, graph
from agi_ai.indexed_core import IndexedCore
from experiments.partitioned_core.run import evaluate, loss, samples


@torch.no_grad()
def extra(model, seed):
    g = torch.Generator().manual_seed(seed + 900000)
    raw = torch.tensor(list(Path("src/agi_ai/raw_numeric.py").read_bytes()))
    bpb = {}
    for n in (10, 32, 128):
        data = raw.unfold(0, n+1, 1)[torch.randint(len(raw)-n, (256,), generator=g)]
        bpb[str(n)] = float(F.cross_entropy(model.language(data[:, :-1]), data[:, -1])
                            / math.log(2))
    known = {}
    state_bytes = {}
    torch.manual_seed(seed+700000)
    for n in (12, 32, 96):
        pairs, nodes, kinds = graph(128, n)
        state = model.encode(pairs)
        node = nodes[:, 0]
        for _ in range(n):
            node = model.edge(state, node, kinds)[0].argmax(1)
        known[str(n)] = int((node == nodes[:, -1]).sum())
        state_bytes[str(n)] = (model.state_bytes(state) if isinstance(model, IndexedCore)
                               else state.numel()*state.element_size()) / len(pairs)
    return {"second_file_bpb": bpb, "known_depth": known, "state_payload_per_episode": state_bytes}


def main():
    torch.set_num_threads(1)
    rows = []
    for seed in (13, 29, 47):
        records = samples(seed, 100, 32)
        for mode in ("delta", "indexed", "indexed_mass"):
            torch.manual_seed(seed)
            model = Core(24) if mode == "delta" else IndexedCore(24, stop_mass=mode == "indexed_mass")
            optimizer = torch.optim.Adam(model.parameters(), lr=.01)
            start = perf_counter()
            for record in records:
                optimizer.zero_grad(set_to_none=True)
                objective = sum(loss(model, task, record[task]) for task in range(3))
                objective.backward()
                optimizer.step()
            elapsed = perf_counter()-start
            row = {"seed": seed, "mode": mode, "updates": 100,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "seconds": elapsed, **evaluate(model, seed), **extra(model, seed)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if seed == 13:
                path = Path(__file__).with_name("weights_"+mode+".npz")
                np.savez_compressed(path, **{k: v.detach().numpy() for k,v in model.state_dict().items()})
                copy = Core(24) if mode == "delta" else IndexedCore(24, stop_mass=mode == "indexed_mass")
                with np.load(path) as data:
                    copy.load_state_dict({k: torch.tensor(data[k]) for k in data.files})
                assert evaluate(copy, seed) == evaluate(model, seed)
    Path(__file__).with_name("results.json").write_text(json.dumps({
        "torch": torch.__version__, "seeds": [13,29,47], "updates": 900,
        "batch_per_task": 32, "rows": rows}, indent=2)+"\n")


if __name__ == "__main__":
    main()
