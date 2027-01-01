"""Opt-in old/target gradient combination on shared Core parameters."""

import torch


def combine_gradients(old, target, mode):
    """Return gradients and pre-combination cosine on shared active parameters.

    None denotes no contribution; task-private heads are left unchanged.
    Orthogonality is only first-order in raw gradient space, not an Adam
    update guarantee.
    """
    if mode not in ("sum", "project", "balanced"):
        raise ValueError("unknown gradient combination")
    shared = [(a, b) for a, b in zip(old, target, strict=True) if a is not None and b is not None]
    if not shared:
        return tuple(a if b is None else b for a, b in zip(old, target, strict=True)), 0.
    dot = sum((a*b).sum() for a,b in shared)
    oa = sum(a.square().sum() for a,_ in shared)
    tb = sum(b.square().sum() for _,b in shared)
    eps = torch.finfo(dot.dtype).eps
    cosine = float(dot / (oa*tb).sqrt().clamp_min(eps))
    coef = torch.minimum(dot, dot.new_zeros(())) / oa.clamp_min(eps)
    balance = (oa.sqrt() / tb.sqrt().clamp_min(eps)).clamp(.25,4.)
    merged = []
    for a,b in zip(old,target,strict=True):
        if a is None or b is None:
            merged.append(a if b is None else b)
        elif mode == "sum":
            merged.append(a+b)
        elif mode == "project":
            merged.append(a+b-coef*a)
        else:
            merged.append(a+balance*b)
    return tuple(merged), cosine


def joint_step(model, optimizer, old_loss, target_loss, mode):
    params = tuple(model.parameters())
    old = torch.autograd.grad(old_loss, params, allow_unused=True)
    target = torch.autograd.grad(target_loss, params, allow_unused=True)
    gradients, cosine = combine_gradients(old, target, mode)
    optimizer.zero_grad(set_to_none=True)
    for p,g in zip(params,gradients,strict=True):
        p.grad = g
    optimizer.step()
    return cosine
