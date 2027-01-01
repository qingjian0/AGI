"""Checkpoint continuation of one raw-byte head; matched front/through replay."""
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import TASKS, evaluate, score

OUT = Path(__file__).parent
BASE = OUT.parent / "unified_sequence/delta_joint.npz"
STEPS = 60
OLD = ("language", "semantic", "memory")


def schedule_index(step, mode):
    """Each old task has 120 examples; same order, differing replay timing."""
    if not 0 <= step < STEPS:
        raise ValueError("invalid step")
    if mode == "mixed":
        return slice(2*step, 2*step+2)
    if mode == "frontloaded":
        return slice(4*step, 4*step+4) if step < STEPS//2 else slice(0, 0)
    if mode == "correction_only":
        return slice(0, 0)
    raise ValueError("invalid mode")


def trim(batch):
    x, y, mask = batch
    length = int(mask.nonzero()[:,1].max())+1
    return x[:,:length], y[:,:length], mask[:,:length]


def main():
    torch.set_num_threads(1)
    with np.load(BASE) as w:
        weights = {k: torch.tensor(w[k]) for k in w.files}
    data = SequenceData(context=128)
    results = []
    for seed in (201, 211, 223):
        held = {t: data.batch(t, split="held", batch_size=64,
                              rng=random.Random(seed+31000+i)) for i,t in enumerate(TASKS)}
        # Independent task RNGs; pre-generate all data and reuse across arms.
        correction_rng = random.Random(seed+32000)
        correction = [data.batch("correction", batch_size=8, rng=correction_rng) for _ in range(STEPS)]
        replay = {t: data.batch(t, batch_size=STEPS*2, rng=random.Random(seed+33000+i))
                  for i,t in enumerate(OLD)}
        m = UnifiedSequence(width=32, memory=True)
        m.load_state_dict(weights)
        pre = evaluate(m, held)
        for mode in ("correction_only", "frontloaded", "mixed"):
            m.load_state_dict(weights)
            # Original checkpoint stores model weights only, reset optimizer identically.
            opt = torch.optim.AdamW(m.parameters(), lr=.001)
            counts = {t:0 for t in TASKS}
            curve = []
            start = perf_counter()
            for step in range(STEPS):
                cb = trim(correction[step])
                corr_loss,_ = score(m,cb)
                total = corr_loss
                counts["correction"] += int(cb[2].sum())
                old_indices = schedule_index(step,mode)
                n = old_indices.stop - old_indices.start
                if n:
                    for t in OLD:
                        batch = trim(tuple(v[old_indices] for v in replay[t]))
                        task_loss,_ = score(m,batch)
                        counts[t] += int(batch[2].sum())
                        total = total + (n/8)*task_loss
                opt.zero_grad(set_to_none=True)
                assert torch.isfinite(total)
                total.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
                if (step+1)%10 == 0:
                    curve.append({"step":step+1, "corr_ce":float(corr_loss.detach()),
                                  "loss":float(total.detach())})
            elapsed=perf_counter()-start
            result = evaluate(m,held)
            row={"seed":seed,"mode":mode,"warm_held":pre,"held":result,"curve":curve,
                 "steps":STEPS,"supervised_bytes":counts,"seconds":elapsed}
            results.append(row)
            print(json.dumps(row),flush=True)
            if seed==201:
                p=OUT/f"{mode}.npz"
                np.savez_compressed(p,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
                other=UnifiedSequence(width=32,memory=True)
                with np.load(p) as w:
                    other.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
                assert evaluate(other,held)==result
        matched=[r for r in results if r["seed"]==seed and r["mode"] in ("frontloaded","mixed")]
        assert matched[0]["supervised_bytes"]==matched[1]["supervised_bytes"]
        (OUT/"results.json").write_text(json.dumps({
            "checkpoint_sha256":hashlib.sha256(BASE.read_bytes()).hexdigest(),
            "single_initialization":True,"data_seeds":[201,211,223],
            "parameters":sum(p.numel() for p in m.parameters()),
            "actual_adam_updates":sum(r["steps"] for r in results),
            "manifest":data.manifest(),"torch":torch.__version__,"rows":results},indent=2)+"\n")


if __name__ == "__main__":
    main()
