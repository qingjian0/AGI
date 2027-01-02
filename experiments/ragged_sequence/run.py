"""Grouped versus previous per-row streaming on inherited model checkpoints."""
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from agi_ai.causal_session import consume, generate
from agi_ai.sequence_stream import SequenceState, _dense
from agi_ai.unified_sequence import UnifiedSequence
from experiments.adaptive_cognition_training.run import HELD, panel, prompt

OUT = Path(__file__).parent


def row_advance(model, ids, previous=None, mask=None):
    # Frozen computation of the previous implementation, including validation.
    if ids.ndim != 2 or ids.dtype != torch.long or not ids.numel():
        raise ValueError("nonempty long byte matrix required")
    if mask is None:
        mask = torch.ones_like(ids, dtype=torch.bool)
    if mask.shape != ids.shape or mask.dtype != torch.bool or mask.device != ids.device:
        raise ValueError("invalid Boolean observation mask")
    if ((ids[mask] < 0) | (ids[mask] >= 256)).any():
        raise ValueError("observed byte id outside [0,256)")
    p = model.embedding.weight
    batch, width = ids.shape[0], model.embedding.embedding_dim
    if previous is not None:
        if not isinstance(previous, SequenceState):
            raise TypeError("invalid sequence state")
        shapes = ((1, batch, width),
                  (batch, width, width) if model.memory else (1, batch, width))
        for t, shape in zip((previous.recurrent, previous.context), shapes, strict=True):
            if t.shape != shape or t.device != p.device or t.dtype != p.dtype:
                raise ValueError("incompatible sequence state")
    if mask.all():
        return _dense(model, ids, previous)
    if previous is None:
        previous = SequenceState(p.new_zeros(1, batch, width),
                                 p.new_zeros(batch, width, width) if model.memory else
                                 p.new_zeros(1, batch, width))
    out, hs, cs = [], [], []
    dim = 0 if model.memory else 1
    for i in range(batch):
        state = SequenceState(previous.recurrent[:, i:i+1], previous.context.narrow(dim, i, 1))
        row = p.new_zeros(ids.shape[1], 256)
        active = mask[i]
        if active.any():
            logits, state = _dense(model, ids[i, active][None], state)
            row[active] = logits[0]
        out.append(row)
        hs.append(state.recurrent)
        cs.append(state.context)
    return torch.stack(out), SequenceState(torch.cat(hs, 1), torch.cat(cs, dim))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    rows = [row for cases in panel(HELD, 603817, 8).values() for row in cases]
    ps = [prompt(*row) for row in rows]
    results = []
    for name in ("delta_joint", "gru_joint"):
        path = OUT.parent / "unified_sequence" / (name + ".npz")
        with np.load(path, allow_pickle=False) as z:
            model = UnifiedSequence(width=z["embedding.weight"].shape[1],
                                    memory=name == "delta_joint").eval()
            model.load_state_dict({k: torch.tensor(z[k]) for k in z.files})
        grouped = model.advance
        reference = MethodType(row_advance, model)
        for batch in (8, 24):
            for mode in ("free", "mixed_active"):
                times = {"row": [], "grouped": []}
                observations = {}
                for t in range(5):
                    # Alternation counters timing drift; retain every timing.
                    for k in ("row", "grouped") if t % 2 == 0 else ("grouped", "row"):
                        model.advance = reference if k == "row" else grouped
                        start = perf_counter()
                        outputs, states = [], []
                        for i in range(0, len(ps), batch):
                            chunk = ps[i:i+batch]
                            s = consume(model, chunk, chunk_size=64)
                            if mode == "free":
                                generated, s = generate(model, s, max_bytes=16)
                                outputs.extend(generated)
                            else:
                                # Simulate mixed activity in an asynchronous batch,
                                # consuming actual CPython answer bytes (not free generation).
                                continuation = [row[0].result for row in rows[i:i+batch]]
                                for offset in range(max(map(len, continuation))):
                                    feed = [p[offset:offset+1] if (j+offset) % 3 != 0 else b""
                                            for j, p in enumerate(continuation)]
                                    s = consume(model, feed, s, chunk_size=1)
                            states.append(s)
                        elapsed = perf_counter() - start
                        times[k].append(elapsed)
                        observations[k] = outputs, states
                    assert observations["row"][0] == observations["grouped"][0]
                    diff = 0.0
                    for a, b in zip(observations["row"][1], observations["grouped"][1], strict=True):
                        for x, y in ((a.next_logits, b.next_logits),
                                     (a.state.recurrent, b.state.recurrent),
                                     (a.state.context, b.state.context)):
                            torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
                            diff = max(diff, float((x-y).abs().max()))
                expected = [case.result for case, _ in rows]
                results.append({"checkpoint": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "batch": batch, "mode": mode, "n_cases": len(ps), "seconds": times,
                                "median_speedup": median(times["row"])/median(times["grouped"]),
                                "max_state_or_logits_abs_diff_last_trial": diff,
                                "free_exact": sum(a == b for a,b in zip(observations["row"][0], expected))
                                if mode == "free" else None})
    result = {"updates": 0, "torch": torch.__version__, "cpu_threads": 1, "rows": results}
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
