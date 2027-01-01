"""Same frozen trained weights, same model decisions; compare complete paths."""
import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from agi_ai.core import Core, graph
from agi_ai.indexed_core import IndexedCore


def timed(fn, repeats=3):
    rows = []
    for _ in range(repeats):
        t = perf_counter()
        value = fn()
        rows.append(perf_counter() - t)
    return value, median(rows)


def neural(m, state, start, kind, steps, stop):
    x, first = start[:, 0], torch.full_like(start[:, 0], -1)
    for i in range(steps):
        z, h = m.edge(state, x, kind)
        if stop:
            first = torch.where((first < 0) & (h > 0), i, first)
        x = torch.where(first < 0, z.argmax(1), x)
    return x[:, None], first[:, None]


def sequential(table, start, steps, stop):
    x, first = start, torch.full_like(start, -1)
    for i in range(steps):
        if stop:
            first = torch.where((first < 0) & table.halt.gather(1, x), i, first)
        x = torch.where(first < 0, table.successor.gather(1, x), x)
    return x, first


def cycle_reference(table, start, steps, stop):
    """Strong non-neural baseline: one finite path, then cycle arithmetic."""
    endpoints, stops = [], []
    for transitions, flags, xs in zip(table.successor.tolist(), table.halt.tolist(),
                                      start.tolist(), strict=True):
        end_row, stop_row = [], []
        for x in xs:
            seen, order = {}, []
            i, halt_at = 0, -1
            while i < steps:
                if stop and flags[x]:
                    halt_at = i
                    break
                if x in seen:
                    begin = seen[x]
                    x = order[begin + (steps-begin) % (i-begin)]
                    break
                seen[x] = i
                order.append(x)
                x = transitions[x]
                i += 1
            end_row.append(x)
            stop_row.append(halt_at)
        endpoints.append(end_row)
        stops.append(stop_row)
    return torch.tensor(endpoints, dtype=torch.long), torch.tensor(stops, dtype=torch.long)


def equal(a, b):
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    rows, hashes = [], {}
    for mode in ("delta", "indexed_mass"):
        model = Core(24) if mode == "delta" else IndexedCore(24, stop_mass=True)
        path = Path("experiments/indexed_core/weights_"+mode+".npz")
        hashes[mode] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as data:
            model.load_state_dict({k: torch.tensor(data[k]) for k in data.files})
        model.eval()
        for seed in (13, 29, 47):
            torch.manual_seed(9900+seed)
            pairs, nodes, kind = graph(8, 96)
            state = model.encode(pairs)
            start = nodes[:, :1]
            table, build = timed(partial(model.compile_rollout, state, kind))
            actual, _ = timed(partial(neural, model, state, start, kind, 96, False))
            assert torch.equal(actual[0], table.run(start, 96, stop=False)[0])
            for steps in (1, 32, 96, 1024, 16384):
                for stop in (False, True):
                    baseline, seq = timed(partial(sequential, table, start, steps, stop))
                    result, jump = timed(partial(table.run, start, steps, stop=stop))
                    equal(baseline, result)
                    cycle, cycle_s = timed(partial(cycle_reference, table, start, steps, stop))
                    equal(cycle, result)
                    direct = None
                    if steps <= 1024:
                        ref, direct = timed(partial(neural, model, state, start, kind, steps, stop))
                        equal(ref, result)
                    rows.append({"mode": mode,"seed": seed,"steps": steps,"stop": stop,
                                     "batch": 8,"table_bytes": table.payload_bytes,"build_s": build,
                                     "direct_s": direct,"sequential_table_s": seq,"jump_s": jump,
                                     "including_build_s": build+jump,
                                     "direct_speedup": direct/(build+jump) if direct else None,
                                     "cycle_reference_s": cycle_s, "cycle_speedup": cycle_s/jump,
                                     "strong_speedup": seq/jump,
                                     "strong_including_build": seq/(build+jump),
                                     "known96_correct": int((actual[0][:,0]==nodes[:,-1]).sum()),
                                     "first_stops": result[1].flatten().tolist()})
    report = {"rows": rows, "weight_sha256": hashes, "seed_count": 3,
              "torch": torch.__version__, "threads": 1, "device": "CPU",
              "note": "Fixed state/weights/kind and hard argmax only. Build included against neural loop. Strong table baseline excludes equally shared table build; no claim of improved inference quality or training."}
    Path(__file__).with_name("results.json").write_text(json.dumps(report, indent=2)+"\n")
    print("all",len(rows),"paired conditions exact")
    for mode in ("delta","indexed_mass"):
        for steps in (1,32,96,1024,16384):
            r=[x for x in rows if x["mode"]==mode and x["steps"]==steps and not x["stop"]]
            print(mode, steps, "neural", median(x["direct_speedup"] for x in r) if steps<=1024 else None,
                  "strong",median(x["strong_speedup"] for x in r),
                  "strong including build",median(x["strong_including_build"] for x in r))


if __name__ == "__main__":
    main()
