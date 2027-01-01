"""Contextual transition geometry: a training-only objective on shared state.

Raw, actually observed byte changes provide self-supervision. Equal byte
transitions across distinct episodes form positive pairs, distinct transitions
form negative pairs. This is a deliberately falsifiable invariance hypothesis:
context-dependent meanings may be harmed by forcing equal surface transitions
to align. It introduces neither a separate task head nor runtime answer logic.
"""
import torch
from torch.nn import functional as F


def observed_prefix(target_mask, language=False):
    """Only positions through the first answer-prediction slot are observed.

    For plain language all input bytes are observed. For answer-supervised
    examples, the first target slot's input is the last prompt byte; later
    teacher-forced answer bytes must not participate in transition learning.
    """
    if target_mask.ndim != 2 or target_mask.dtype != torch.bool:
        raise ValueError("expected Boolean target mask")
    if language:
        return torch.ones_like(target_mask)
    if not target_mask.any(dim=1).all():
        raise ValueError("each example requires at least one target")
    end = target_mask.long().argmax(dim=1)
    return torch.arange(target_mask.shape[1], device=target_mask.device)[None, :] <= end[:, None]


def transition_geometry(hidden, ids, observed, *, corrupt=False):
    """Balanced positive/negative cosine loss over 1- and 2-byte transitions.

    Each positive pairs different rows with identical observed suffixes,
    and its negative has a distinct suffix. The shuffled-label control keeps
    label multiplicities, but rotates them relative to the actual transitions.
    No future target, labels or external task-specific information is used.
    """
    if hidden.ndim != 3 or hidden.shape[:2] != ids.shape or ids.shape != observed.shape:
        raise ValueError("incompatible transition tensors")
    if ids.dtype != torch.long or observed.dtype != torch.bool:
        raise ValueError("invalid byte or mask type")
    if ((ids[observed] < 0) | (ids[observed] > 255)).any():
        raise ValueError("invalid observed byte")
    losses, pair_counts = [], []
    for h in (1, 2):
        if ids.shape[1] <= h:
            pair_counts.append(0)
            continue
        valid = observed[:, h:].clone()
        for lag in range(1, h + 1):
            valid &= observed[:, h-lag:ids.shape[1]-lag]
        rows, times = valid.nonzero(as_tuple=True)
        if len(rows) < 2:
            pair_counts.append(0)
            continue
        t = times + h
        keys = ids[rows, t]
        if h == 2:
            keys = keys + 256 * ids[rows, t - 1]
        states = hidden[rows, t] - hidden[rows, t - h]
        if corrupt:
            # Rotation preserves the empirical key-frequency distribution.
            # It can leave a small number of genuine matches; no claim that
            # every corrupted label is unrelated.
            keys = keys.roll(max(len(keys) // 3, 1))
        order = torch.argsort(keys, stable=True)
        a, b = order[:-1], order[1:]
        good = (keys[a] == keys[b]) & (rows[a] != rows[b])
        a, b = a[good], b[good]
        c = (a + len(keys) // 2) % len(keys)
        valid_neg = keys[a] != keys[c]
        a, b, c = a[valid_neg], b[valid_neg], c[valid_neg]
        pair_counts.append(len(a))
        if len(a):
            pos = F.cosine_similarity(states[a], states[b], dim=-1, eps=1e-6)
            neg = F.cosine_similarity(states[a], states[c], dim=-1, eps=1e-6)
            losses.append(((1 - pos) + F.relu(neg - .1)).mean() / 2)
    return (torch.stack(losses).mean() if losses else hidden.sum() * 0.0,
            tuple(pair_counts))


def forward_with_state(model, ids, observed):
    """Capture the existing shared normalized state without adding parameters.

    Contiguous prefixes are required because UnifiedSequence internally packs
    masked observations; for these prefixes the packed and public positions
    coincide. The hook is removed even if forward raises.
    """
    if observed.shape != ids.shape or observed.dtype != torch.bool:
        raise ValueError("invalid observation mask")
    if (observed[:, 1:] & ~observed[:, :-1]).any():
        raise ValueError("expected contiguous observed prefixes")
    states = []
    handle = model.norm.register_forward_hook(lambda module, inputs, output: states.append(output))
    try:
        logits = model(ids, mask=observed)
    finally:
        handle.remove()
    if len(states) != 1:
        raise RuntimeError("unexpected shared-state forward count")
    return logits, states[0]
