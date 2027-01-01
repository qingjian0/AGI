"""Atomic, resumable CPU sequence training snapshots.

Only load checkpoints you trust. PyTorch's restricted weights-only loader
rejects arbitrary executable pickle globals. A snapshot binds the model state,
optimizer, CPU RNG, independent Python data RNGs and next update cursor.
"""
import os
import random
import tempfile
from copy import deepcopy
from pathlib import Path

import torch


def _optimizer_contract(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    try:
        groups = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    except KeyError as exc:
        raise ValueError("optimizer includes parameters outside the model") from exc
    return {"type": type(optimizer).__module__+"."+type(optimizer).__qualname__,
            "groups": groups}


def save_checkpoint(path, model, optimizer, data_rngs, next_step):
    if not isinstance(next_step, int) or next_step < 0:
        raise ValueError("invalid next update cursor")
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("this checkpoint contract supports CPU only")
    if not all(isinstance(r, random.Random) for r in data_rngs.values()):
        raise TypeError("data streams must use explicit Python Random instances")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "version": 1, "next_step": next_step,
        "optimizer_contract": _optimizer_contract(model, optimizer),
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "data_rngs": {name: r.getstate() for name, r in data_rngs.items()},
    }
    fd, tmp = tempfile.mkstemp(prefix=path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(snapshot, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_checkpoint(path, model, optimizer, data_rngs):
    """Restore a matching architecture and optimizer, returning next update."""
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("this checkpoint contract supports CPU only")
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    if (snapshot.get("version") != 1
            or not isinstance(snapshot.get("next_step"), int)
            or snapshot["next_step"] < 0
            or set(snapshot["data_rngs"]) != set(data_rngs)
            or snapshot.get("optimizer_contract") != _optimizer_contract(model, optimizer)
            or not all(isinstance(r, random.Random) for r in data_rngs.values())):
        raise ValueError("incompatible checkpoint contract")
    current = model.state_dict()
    saved = snapshot["model"]
    if set(current) != set(saved) or any(
            current[k].shape != saved[k].shape or current[k].dtype != saved[k].dtype
            for k in current):
        raise ValueError("incompatible model tensors")
    # Validate RNG payloads before altering any live state.
    torch.Generator(device="cpu").set_state(snapshot["torch_rng"])
    random.Random().setstate(snapshot["python_rng"])
    for state in snapshot["data_rngs"].values():
        random.Random().setstate(state)
    # Restore transactionally if a malformed optimizer/state tensor fails.
    old_model, old_opt = deepcopy(current), deepcopy(optimizer.state_dict())
    try:
        model.load_state_dict(saved, strict=True)
        optimizer.load_state_dict(snapshot["optimizer"])
    except Exception:
        model.load_state_dict(old_model, strict=True)
        optimizer.load_state_dict(old_opt)
        raise
    torch.set_rng_state(snapshot["torch_rng"])
    random.setstate(snapshot["python_rng"])
    for name, rng in data_rngs.items():
        rng.setstate(snapshot["data_rngs"][name])
    return snapshot["next_step"]
