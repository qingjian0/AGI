"""Train free-running shared-state transitions without external labels or heads.

A soft predicted byte drives the *same* recurrent/associative state transition
used for observed bytes. Match this imagined trajectory to the stopped-gradient
state obtained by consuming genuinely observed continuation bytes. Auxiliary
training uses only observed prefixes, not hidden target labels. Expected
embedding is a differentiable approximation, not exact probability marginalization.
"""

from collections import Counter
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .sequence_stream import SequenceState
from .unified_sequence import DeltaSequence


def embedded_step(model, embedding, state):
    """Exactly one model transition accepting an embedding rather than byte ID."""
    if embedding.ndim != 2 or not isinstance(state, SequenceState):
        raise ValueError("expected batched embeddings and SequenceState")
    x, hidden = model.recurrent(embedding[:, None], state.recurrent)
    if not model.memory:
        out, context = model.context(x, state.context)
    elif isinstance(model.context, DeltaSequence):
        layer = model.context
        q, k, v = layer.qkv(x).chunk(3, -1)
        q, k, v = F.normalize(q, dim=-1), F.normalize(k, dim=-1), v.tanh()
        beta = layer.rate(x).sigmoid()
        context = state.context + k.transpose(1, 2).bmm(beta * (v - k.bmm(state.context)))
        read = q.bmm(context)
        gate = layer.gate(x).sigmoid()
        out = layer.output(gate * read + (1 - gate) * layer.transform(x).tanh())
    else:
        raise TypeError("requires GRU or DeltaSequence context")
    return model.decoder(model.norm(x + out))[:, 0], SequenceState(hidden, context)


def state_distance(a, b, *, shuffled=False, reduction="mean"):
    """Per-row cosine distances of recurrent and contextual state, equal weighting."""
    h_a, h_b = a.recurrent[0], b.recurrent[0]
    # Delta memory is [B,W,W], GRU memory is [1,B,W].
    c_a = a.context[0] if a.context.shape[0] == 1 and a.context.ndim == 3 else a.context
    c_b = b.context[0] if b.context.shape[0] == 1 and b.context.ndim == 3 else b.context
    # Use known batch size to disambiguate when delta memory has batch=1.
    batch = h_a.shape[0]
    c_a, c_b = c_a.reshape(batch, -1), c_b.reshape(batch, -1)
    if shuffled:
        if batch < 2:
            raise ValueError("shuffled control needs two or more rows")
        h_b, c_b = h_b.roll(1, 0), c_b.roll(1, 0)
    rows = (2 - F.cosine_similarity(h_a, h_b.detach(), dim=-1, eps=1e-7)
            - F.cosine_similarity(c_a, c_b.detach(), dim=-1, eps=1e-7)) / 2
    if reduction == "none":
        return rows
    if reduction != "mean":
        raise ValueError("unknown reduction")
    return rows.mean()


def imagined_rollout(model, prefix, observed_future, *, shuffled=False, margin=None):
    """Forecast several hidden states using no true future input on the online branch."""
    if (prefix.ndim != 2 or observed_future.ndim != 2
            or prefix.shape[0] != observed_future.shape[0]
            or prefix.shape[1] == 0 or observed_future.shape[1] == 0):
        raise ValueError("nonempty batch-aligned prefix and future required")
    if margin is not None and (shuffled or margin <= 0):
        raise ValueError("positive contrastive margin requires the true target")
    logits, imagined = model.advance(prefix)
    logits = logits[:, -1]
    teacher = imagined.detach()
    losses = []
    for i in range(observed_future.shape[1]):
        # No future bytes enter this branch. Only the expected embedding under
        # the model's own distribution is consumed at each recursive step.
        logits, imagined = embedded_step(model, logits.softmax(-1) @ model.embedding.weight,
                                         imagined)
        with torch.no_grad():
            _, teacher = model.advance(observed_future[:, i:i+1], teacher)
        if margin is None:
            losses.append(state_distance(imagined, teacher, shuffled=shuffled))
        else:
            positive = state_distance(imagined, teacher, reduction="none")
            negative = state_distance(imagined, teacher, shuffled=True, reduction="none")
            losses.append((positive + F.relu(margin + positive - negative)).mean())
    return torch.stack(losses), logits, imagined


@dataclass(frozen=True)
class InterventionCase:
    prompt: bytes
    answer: bytes


def _episode(names, initial, commands, query):
    state = dict(zip(names, initial, strict=True))
    lines = [f"{k}={state[k]}" for k in names]
    for op, a, b in commands:
        if op == "copy":
            state[a] = state[b]
            lines.append(f"{a}={b}  ")
        elif op == "plus":
            state[a] = (state[a] + state[b]) % 10
            lines.append(f"{a}+={b} ")
        elif op == "swap":
            state[a], state[b] = state[b], state[a]
            lines.append(f"{a}<>{b} ")
        else:
            raise ValueError("unknown operation")
    # Fixed-width raw record protocol. Task labels come from actual state updates.
    return InterventionCase((";".join(lines) + f";{query}?").encode(), str(state[query]).encode())


def intervention_pair(rng, *, depth=4, alphabet="abcd"):
    """Counterfactuals preserving input byte multiset but changing queried state."""
    if depth < 2:
        raise ValueError("need at least two transitions")
    for _ in range(300):
        names = rng.sample(list(alphabet), 3)
        initial = rng.sample(range(10), 3)
        cmds = []
        for _ in range(depth):
            a, b = rng.sample(names, 2)
            cmds.append((rng.choice(("copy", "plus", "swap")), a, b))
        i, j = rng.sample(range(depth), 2)
        changed = cmds.copy()
        changed[i], changed[j] = changed[j], changed[i]
        q = rng.choice(names)
        left, right = _episode(names, initial, cmds, q), _episode(names, initial, changed, q)
        if left.answer != right.answer:
            assert len(left.prompt) == len(right.prompt)
            assert Counter(left.prompt) == Counter(right.prompt)
            return (left, right) if rng.randrange(2) else (right, left)
    raise RuntimeError("could not generate an output-changing intervention")


def encode_interventions(examples):
    raw = [x.prompt + x.answer for x in examples]
    if len({len(x) for x in raw}) != 1:
        raise ValueError("equal-length episodes required")
    ids = torch.as_tensor([list(x[:-1]) for x in raw], dtype=torch.long)
    target = torch.as_tensor([x[-1] for x in raw], dtype=torch.long)
    return ids, target
