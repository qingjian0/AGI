"""Actual inherited-weight resume plus delayed malformed-Adam-state failure."""
import hashlib
import json
import random
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_checkpoint import load_checkpoint, save_checkpoint
from agi_ai.sequence_data import SequenceData
from experiments.semantic_noncopy.run import NumericSequence

OUT = Path(__file__).parent
BASE = OUT.parent / "longer_real_training/809_cooldown.npz"


def setup(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    model = NumericSequence()
    with np.load(BASE, allow_pickle=False) as arrays:
        model.load_state_dict({k: torch.tensor(arrays[k]) for k in arrays.files})
    opt = torch.optim.AdamW(model.parameters(), lr=.0005, amsgrad=True)
    return model, opt, {"language": random.Random(seed), "memory": random.Random(seed+1)}


def train(model, opt, rngs, data, start, stop):
    losses = []
    for i in range(start, stop):
        task = "language" if i % 2 == 0 else "memory"
        x, y, mask = data.batch(task, batch_size=4, rng=rngs[task])
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x)[mask], y[mask]) * (.95+.1*torch.rand(()))
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = SequenceData(1130, context=128)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"snapshot.pt"
        for seed in (11301, 11302):
            model, opt, rngs = setup(seed)
            full = train(model, opt, rngs, data, 0, 16)
            expected = {k: v.clone() for k, v in model.state_dict().items()}
            expected_moments = {i: {k: v.clone() for k, v in state.items()}
                                for i, state in opt.state_dict()["state"].items()}
            model, opt, rngs = setup(seed)
            resumed = train(model, opt, rngs, data, 0, 7)
            t = perf_counter()
            save_checkpoint(path, model, opt, rngs, 7)
            save_ms = (perf_counter()-t)*1000
            model, opt, rngs = setup(seed+1000)
            t = perf_counter()
            cursor = load_checkpoint(path, model, opt, rngs)
            load_ms = (perf_counter()-t)*1000
            resumed += train(model, opt, rngs, data, cursor, 16)
            assert full == resumed
            assert all(torch.equal(v, expected[k]) for k, v in model.state_dict().items())
            assert all(torch.equal(v, expected_moments[i][k])
                       for i, state in opt.state_dict()["state"].items()
                       for k, v in state.items())
            rows.append({"seed": seed, "cursor": cursor, "updates_per_arm": 16,
                         "loss_exact": True, "weights_exact": True, "moments_exact": True,
                         "snapshot_bytes": path.stat().st_size, "save_ms": save_ms,
                         "load_ms": load_ms, "losses": full})
        malformed = torch.load(path, weights_only=True)
        first = next(iter(malformed["optimizer"]["state"].values()))
        first["exp_avg"] = torch.zeros(2)
        torch.save(malformed, path)
        # PyTorch itself accepts the malformed moment; before adding validation,
        # sequence_checkpoint had exactly this load_state_dict acceptance path.
        model, opt, rngs = setup(11303)
        model.load_state_dict(malformed["model"])
        opt.load_state_dict(malformed["optimizer"])
        try:
            train(model, opt, rngs, data, 0, 1)
        except RuntimeError as exc:
            delayed_failure = str(exc)
        else:
            raise AssertionError("malformed Adam moment did not fail")
        model, opt, rngs = setup(11304)
        try:
            load_checkpoint(path, model, opt, rngs)
        except ValueError as exc:
            immediate_failure = str(exc)
        else:
            raise AssertionError("new validation failed to reject")
    result = {"base_weight_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
              "completed_updates": 64, "failed_update_attempts": 1,
              "paired_runs": rows, "old_load_accepted": True,
              "old_delayed_failure": delayed_failure,
              "new_immediate_rejection": immediate_failure,
              "torch": torch.__version__}
    (OUT/"results.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
