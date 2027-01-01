"""Measure actual inherited-copy free generation, including prefix ingestion."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.causal_session import consume, generate
from agi_ai.independent_semantics import _greedy
from experiments.adaptive_cognition_training.run import HELD, new_model, panel, prompt

OUT = Path(__file__).parent


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    weights = OUT.parent / "adaptive_cognition_training/copy31.npz"
    model = new_model("copy31").eval()
    with np.load(weights, allow_pickle=False) as z:
        model.load_state_dict({k: torch.tensor(z[k]) for k in z.files})
    cases = [row for rows in panel(HELD, 37209, 4).values() for row in rows]
    data = []
    for batch in (1, 8):
        elapsed = {"full": [], "stream": []}
        exact = 0
        for i in range(0, len(cases), batch):
            rows = cases[i:i+batch]
            ps = [prompt(*row) for row in rows]
            start = perf_counter()
            a = _greedy(model, ps, limit=24)
            elapsed["full"].append(perf_counter()-start)
            start = perf_counter()
            b, state = generate(model, consume(model, ps), max_bytes=24)
            elapsed["stream"].append(perf_counter()-start)
            assert a == b
            exact += sum(x == case.result for x, (case, _) in zip(a, rows, strict=True))
            assert [len(x) for x in state.state.ids] == [len(p)+len(g) for p, g in
                                                       zip(ps, b, strict=True)]
        full, stream = map(sum, (elapsed["full"], elapsed["stream"]))
        data.append({"batch": batch, "cases": len(cases), "exact": exact, "identical": len(cases),
                         "full_seconds": full, "stream_seconds": stream, "speedup": full/stream})
    result = {"weight_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                  "torch": torch.__version__, "updates": 0, "scope": "exact learned copy; CPU",
                  "pointer_bytes_per_observed_byte": 31*4+8, "rows": data}
    (OUT/"results.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
