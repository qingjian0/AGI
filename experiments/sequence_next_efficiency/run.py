"""Matched real-text optimization steps and free generation on ragged streams."""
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


def fixture(source, length):
    # Vary previous history lengths, preserve contiguous per-row text.
    # A hole in the rectangular tensor is not a byte observation.
    chunk = length // 4
    counts = [[chunk//4, chunk, chunk, chunk],
              [chunk//2, chunk, chunk, chunk],
              [chunk, chunk, chunk, chunk],
              [chunk//2, chunk, chunk, chunk],
              [0, chunk, chunk, chunk],
              [chunk//4, chunk, chunk, chunk],
              [chunk, chunk, chunk, 0],
              [chunk, chunk, chunk, chunk]]
    ids = torch.full((len(counts), length), -1, dtype=torch.long)
    targets = ids.clone()
    for i, row in enumerate(counts):
        offset = 257*i + 200
        for j, count in enumerate(row):
            observed = source[offset:offset+count+1]
            assert len(observed) == count+1
            ids[i, j*chunk:j*chunk+count] = torch.tensor(list(observed[:-1]), dtype=torch.long)
            targets[i, j*chunk:j*chunk+count] = torch.tensor(list(observed[1:]), dtype=torch.long)
            offset += count
    return ids, targets, counts


def model_load():
    model = CopySequence(31)
    with np.load(WEIGHTS, allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return model


def train_case(length, mode, path):
    torch.set_num_threads(1)
    torch.manual_seed(9771)
    source = Path(textwrap.__file__).read_bytes()
    ids, targets, counts = fixture(source, length)
    mask = ids >= 0
    model = model_load()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    times, saved, losses = [], [], []
    first = {}
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        num_bytes = 0

        def pack(t):
            nonlocal num_bytes
            num_bytes += t.numel()*t.element_size()
            return t

        start = perf_counter()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            if mode.startswith("whole"):
                kwargs = {} if mode == "whole_dense" else {
                    "pointer_block_size": 64, "recompute_pointer": True}
                logits = model(ids, mask, **kwargs)
            else:
                state, outputs = None, []
                for j in range(0, length, length//4):
                    sl = slice(j, j+length//4)
                    y, state = model.advance(ids[:, sl], state, mask[:, sl], grouped=mode=="grouped")
                    outputs.append(y)
                logits = torch.cat(outputs, dim=1)
            loss = -logits[mask].gather(-1, targets[mask][:, None]).mean()
        loss.backward()
        opt.step()
        times.append(perf_counter()-start)
        saved.append(num_bytes)
        losses.append(float(loss.detach()))
        if step == 0:
            first = {"logits": logits.detach().numpy(),
                     "grads": np.concatenate([p.grad.detach().numpy().ravel()
                                               for p in model.parameters()])}
    np.savez_compressed(path, **first, final=np.concatenate([
        p.detach().numpy().ravel() for p in model.parameters()]))
    return {"length": length, "mode": mode, "updates": 4,
            "targets": int(mask.sum())*4, "counts": counts,
            "seconds": times, "median_seconds_after_first": statistics.median(times[1:]),
            "saved_forward_logical_bytes": saved, "losses": losses,
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "weight_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
            "torch": torch.__version__}


def generation_case(mode):
    torch.set_num_threads(1)
    source = Path(textwrap.__file__).read_bytes()
    model = model_load().eval()
    grouped = mode == "grouped"
    batch, n, cap = 16, 512, 32
    lengths = [128 + (i*23)%385 for i in range(batch)]
    ids = torch.full((batch, n), -1, dtype=torch.long)
    for i, length in enumerate(lengths):
        ids[i, :length] = torch.tensor(list(source[201*i:201*i+length]))
    mask = ids >= 0
    times, outputs_list, prefill = [], [], []
    with torch.no_grad():
        for _ in range(4):
            start = perf_counter()
            output, state = model.advance(ids, mask=mask, grouped=grouped)
            prefill.append(perf_counter()-start)
            last = output[torch.arange(batch), torch.tensor(lengths)-1]
            # Fixed maximum count; prompt-only greedy generation, with no teacher values.
            # This diagnostic intentionally consumes all 32 bytes, including newline.
            outputs = []
            start = perf_counter()
            for _ in range(cap):
                token = last.argmax(-1)[:, None]
                outputs.append(token[:, 0])
                last, state = model.advance(token, state, grouped=grouped)
                last = last[:, 0]
            times.append(perf_counter()-start)
            outputs_list.append(torch.stack(outputs, dim=1).tolist())
    assert all(o == outputs_list[0] for o in outputs_list)
    return {"mode": mode, "batch": batch, "prompt_lengths": lengths,
            "generated_bytes_per_repeat": batch*cap, "generation_seconds": times,
            "median_seconds_after_first": statistics.median(times[1:]),
            "prefill_seconds": prefill, "generated_ids": outputs_list[0],
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "source_sha256": hashlib.sha256(source).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int)
    parser.add_argument("--mode", choices=["row", "grouped", "whole_dense", "whole_recompute"])
    parser.add_argument("--path", type=Path)
    parser.add_argument("--generation", action="store_true")
    args = parser.parse_args()
    if args.mode:
        result = generation_case(args.mode) if args.generation else train_case(
            args.length, args.mode, args.path)
        print(json.dumps(result))
        return
    training = []
    mod = "experiments.sequence_next_efficiency.run"
    for length in (256, 512):
        rows = []
        for mode in ("row", "grouped", "whole_dense", "whole_recompute"):
            path = Path("/tmp") / f"nc_groupedcopy_{length}_{mode}.npz"
            raw = subprocess.check_output([sys.executable, "-m", mod, "--length", str(length),
                                           "--mode", mode, "--path", str(path)], text=True)
            row = json.loads(raw)
            rows.append(row)
            print(raw.strip(), flush=True)
        with np.load(Path("/tmp") / f"nc_groupedcopy_{length}_row.npz") as ref:
            for row in rows:
                with np.load(Path("/tmp") / f"nc_groupedcopy_{length}_{row['mode']}.npz") as got:
                    row["max_abs_diff"] = {k: float(np.max(np.abs(got[k]-ref[k])))
                                           for k in ref.files}
                    row["argmax_equal"] = bool(np.array_equal(got["logits"].argmax(-1),
                                                               ref["logits"].argmax(-1)))
        training.extend(rows)
    generations = []
    for mode in ("row", "grouped"):
        raw = subprocess.check_output([sys.executable, "-m", mod, "--mode", mode,
                                       "--generation"], text=True)
        result = json.loads(raw)
        generations.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "generated_ids"}), flush=True)
    data = {"training": training, "generation": generations,
            "generation_equal": generations[0]["generated_ids"] == generations[1]["generated_ids"]}
    (OUT/"results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
