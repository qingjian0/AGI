"""End-to-end actual interrupted training with a restored data cursor."""
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.sequence_checkpoint import load_checkpoint, save_checkpoint
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence

OUT = Path(__file__).parent
TASKS = ("language", "semantic", "memory", "correction")


def setup(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    net = UnifiedSequence(24)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    rngs = {t: random.Random(seed+17*i) for i, t in enumerate(TASKS)}
    return net, opt, rngs


def train(net, opt, rngs, data, start, stop):
    losses = []
    for step in range(start, stop):
        x, y, mask = data.batch(TASKS[step % 4], batch_size=4,
                                rng=rngs[TASKS[step % 4]])
        # Deliberate stochastic dropout-free input perturbation in auxiliary
        # noise scalar; identical RNG is required for the same gradient.
        weight = .9 + .2*torch.rand(())
        opt.zero_grad()
        loss = weight * F.cross_entropy(net(x)[mask], y[mask])
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = SequenceData(seed=372, context=128)
    rows = []
    for seed in (389, 397):
        net, opt, rngs = setup(seed)
        full = train(net, opt, rngs, data, 0, 24)
        final = {k: v.clone() for k, v in net.state_dict().items()}
        net, opt, rngs = setup(seed)
        part = train(net, opt, rngs, data, 0, 9)
        path = OUT / f"snapshot_{seed}.pt"
        save_checkpoint(path, net, opt, rngs, 9)
        net, opt, rngs = setup(seed+999)
        cursor = load_checkpoint(path, net, opt, rngs)
        part += train(net, opt, rngs, data, cursor, 24)
        assert full == part
        assert all(torch.equal(final[k], v) for k,v in net.state_dict().items())
        with torch.no_grad():
            x, y, mask = data.batch("language", split="held", batch_size=16,
                                    rng=random.Random(999))
            held = float(F.cross_entropy(net(x)[mask], y[mask]))/math.log(2)
        rows.append({"seed": seed, "split_at": cursor, "updates_full": 24,
                     "updates_resumed": 24, "max_loss_diff": 0.0,
                     "max_parameter_diff": 0.0, "held_bpb": held,
                     "checkpoint_bytes": path.stat().st_size,
                     "loss_curve": full})
        path.unlink()  # Save only reproducible metrics; no public RNG snapshots.
    (OUT/"results.json").write_text(json.dumps({"training_updates": 96, "rows": rows},
                                               indent=2)+"\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
