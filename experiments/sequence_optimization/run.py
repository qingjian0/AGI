"""Actual inherited copy-model CPU training cost, matched real source windows."""
import argparse
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import textwrap
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.adaptive_cognition_training import CopySequence

OUT = Path(__file__).parent
WEIGHTS = OUT.parent / "adaptive_cognition_training/copy31.npz"


def case(length, mode):
    torch.set_num_threads(1)
    torch.manual_seed(883)
    source = Path(textwrap.__file__).read_bytes()
    model = CopySequence(31)
    with np.load(WEIGHTS, allow_pickle=False) as z:
        model.load_state_dict({k: torch.tensor(z[k]) for k in z.files})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # Pinned within-run independent contiguous windows, same bytes across arms.
    ids = torch.tensor([list(source[k:k+length+1]) for k in (0, 1024, 2048, 3072)])
    kwargs = {} if mode == "dense" else {
        "pointer_block_size": 64, "recompute_pointer": mode == "recompute"}
    times, saved, losses = [], [], []
    first_logits, first_grads = None, None
    for i in range(4):
        bytes_saved = 0

        def pack(t):
            nonlocal bytes_saved
            bytes_saved += t.numel() * t.element_size()
            return t

        opt.zero_grad(set_to_none=True)
        start = perf_counter()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            logits = model(ids[:, :-1], **kwargs)
            loss = -logits.gather(-1, ids[:, 1:, None]).mean()
        loss.backward()
        opt.step()
        times.append(perf_counter()-start)
        saved.append(bytes_saved)
        losses.append(float(loss.detach()))
        if i == 0:
            first_logits = logits.detach().numpy()
            first_grads = np.concatenate([p.grad.detach().numpy().ravel()
                                         for p in model.parameters()])
    np.savez_compressed(Path("/tmp") / f"seqopt_{length}_{mode}.npz",
                        logits=first_logits, grads=first_grads,
                        final=np.concatenate([p.detach().numpy().ravel() for p in model.parameters()]))
    return {"length": length, "mode": mode, "updates": 4, "targets": length*4*4,
            "times": times, "median_seconds_excluding_first": statistics.median(times[1:]),
            "saved_forward_logical_bytes": saved, "peak_process_rss_kib": resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss, "losses": losses,
            "weight_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(source).hexdigest(), "torch": torch.__version__}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int)
    p.add_argument("--mode", choices=["dense", "blocked", "recompute"])
    args = p.parse_args()
    if args.length:
        print(json.dumps(case(args.length, args.mode)))
        return
    results = []
    for length in (256, 1024):
        rows = []
        for mode in ("dense", "blocked", "recompute"):
            raw = subprocess.check_output([sys.executable, "-m",
                                           "experiments.sequence_optimization.run",
                                           "--length", str(length), "--mode", mode], text=True)
            row = json.loads(raw)
            rows.append(row)
            print(json.dumps(row), flush=True)
        with np.load(Path("/tmp") / f"seqopt_{length}_dense.npz") as reference:
            for row in rows:
                path = Path("/tmp") / f"seqopt_{length}_{row['mode']}.npz"
                with np.load(path) as tested:
                    row["max_abs_diff"] = {k: float(np.max(np.abs(reference[k]-tested[k])))
                                           for k in reference.files}
                    row["argmax_equal"] = bool(np.array_equal(reference["logits"].argmax(-1),
                                                               tested["logits"].argmax(-1)))
        results.extend(rows)
    (OUT/"results.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
