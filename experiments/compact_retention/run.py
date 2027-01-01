"""Matched Core replay, packed replay and embedding anchoring."""
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.compact_retention import anchor_loss, embedding_anchor, pack_replay, unpack_replay
from agi_ai.core import Core
from agi_ai.core_relation import relation_loss
from agi_ai.core_retention import replay_schedule
from experiments.core_retention.run import episodes, metrics, old_batch, old_loss, update


def main():
    torch.set_num_threads(1)
    rows = []
    root = Path(__file__).parent
    for seed in (13, 29, 47):
        torch.manual_seed(seed)
        base = Core(24)
        opt = torch.optim.Adam(base.parameters(), lr=.01)
        ledger = [old_batch(32) for _ in range(60)]
        for record in ledger:
            update(opt, sum(old_loss(base, t, record[t]) for t in record))
        before = metrics(base, seed)
        old = {k: [r[k] for r in ledger[::5]] for k in ledger[0]}
        storage = sum(x.numel()*x.element_size() for v in old.values() for r in v for x in r)
        start = perf_counter()
        # Each replay batch an independent compressed record; decode only when fetched.
        packed = {k: [pack_replay([r]) for r in v] for k, v in old.items()}
        pack_time = perf_counter() - start
        packed_bytes = sum(len(x) for v in packed.values() for x in v)
        anchor = embedding_anchor(base)
        target = [episodes(torch.Generator().manual_seed(seed + 9821 + i), 32, 128, 2)
                  for i in range(120)]
        prior = None
        for arm in ("target84", "target120", "full", "packed", "anchor"):
            m = copy.deepcopy(base)
            opt2 = torch.optim.Adam(m.parameters(), lr=.01)
            schedule = replay_schedule(84, 36, "after") if arm in ("full", "packed") else (
                replay_schedule(84 if arm == "target84" else 120, 0, "after"))
            start = perf_counter()
            decode = 0.
            for task, i in schedule:
                if task == "target":
                    loss = relation_loss(m, *target[i], 2)
                    if arm == "anchor":
                        loss = loss + 10 * anchor_loss(m, anchor)
                else:
                    if arm == "packed":
                        t0 = perf_counter()
                        r = unpack_replay(packed[task][i])[0]
                        decode += perf_counter() - t0
                    else:
                        r = old[task][i]
                    loss = old_loss(m, task, r)
                update(opt2, loss)
            elapsed = perf_counter() - start
            result = metrics(m, seed)
            if arm == "full":
                prior = copy.deepcopy(m.state_dict())
            if arm == "packed":
                assert all(torch.equal(v, prior[k]) for k,v in m.state_dict().items())
            row = {"seed": seed, "arm": arm, "updates": len(schedule), "before": before,
                   "after": result, "seconds": elapsed, "decode_seconds": decode,
                   "compile_seconds": pack_time if arm == "packed" else 0.,
                   "payload_bytes": {"full": storage,"packed": packed_bytes,
                                     "anchor": anchor.numel()*anchor.element_size()}.get(arm,0),
                   "packed_peak_decoded_tensor_bytes": max(
                       sum(x.numel()*x.element_size() for x in rec)
                       for stream in old.values() for rec in stream) if arm == "packed" else 0}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if seed == 13 and arm == "packed":
                np.savez_compressed(root/"weights_seed13.npz",
                                    **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    (root/"results.json").write_text(json.dumps({"torch":torch.__version__, "rows":rows,
                                                "source_sha256":{p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                                                 for p in ("src/agi_ai/core.py","src/agi_ai/state.py","src/agi_ai/capacity.py","src/agi_ai/raw_numeric.py")},
                                                "warm_updates":180}, indent=2)+"\n")


if __name__ == "__main__":
    main()
