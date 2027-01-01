"""Actual model inference on long held-source byte streams, not semantic evaluation."""
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from agi_ai.indexed_core import IndexedCore


def timed(fn):
    fn()
    durations = []
    for _ in range(3):
        start = perf_counter()
        value = fn()
        durations.append(perf_counter()-start)
    return value, median(durations)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    paths = [p for p in subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "852e2a9", "src", "experiments"],
        text=True).splitlines() if p.endswith(".py") and p != "src/agi_ai/state.py"]
    raw = b"\n".join(Path(p).read_bytes() for p in paths)
    fast = IndexedCore(24, compiled=True, stop_mass=True)
    slow = IndexedCore(24, compiled=False, stop_mass=True)
    with np.load(Path(__file__).with_name("weights_indexed_mass.npz")) as data:
        weights = {k: torch.tensor(data[k]) for k in data.files}
    fast.load_state_dict(weights)
    slow.load_state_dict(weights)
    fast.eval()
    slow.eval()
    rows = []
    for length in (8192, 65536, len(raw)-1):
        x = torch.tensor(list(raw[:length]), dtype=torch.long)[None]
        a, t1 = timed(lambda x=x: slow.language(x))
        b, t2 = timed(lambda x=x: fast.language(x))
        error = float((a-b).abs().max())
        assert error < 5e-5 and torch.equal(a.argmax(-1), b.argmax(-1))
        state = fast.encode(x.unfold(1, 2, 1))
        payload = IndexedCore.state_bytes(state)
        original = IndexedCore.state_bytes(x.unfold(1, 2, 1))
        rows.append({"input_bytes": length, "raw_seconds": t1, "indexed_seconds": t2,
                     "speedup": t1/t2, "pair_payload_bytes": original,
                     "compiled_payload_bytes": payload, "payload_ratio": original/payload,
                     "source_backing_bytes": x.untyped_storage().nbytes(),
                     "backing_to_index_ratio": x.untyped_storage().nbytes()/payload,
                     "max_logit_error": error, "predicted": int(b.argmax(-1)),
                     "actual": raw[length]})
    Path(__file__).with_name("long_stream.json").write_text(json.dumps({
        "source_commit": "852e2a9", "source_files": len(paths), "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(), "rows": rows,
        "warning": "unfold pair view can share raw storage; payload ratio is logical pair tensor not physical peak"
    }, indent=2)+"\n")


if __name__ == "__main__":
    main()
