"""Shared associative state for ordered symbol pairs and iterative lookup."""

import json

import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.unified import UnifiedModel


class RelationState(UnifiedModel):
    def __init__(self, width=16, symbols=12):
        super().__init__(width)
        self.embedding = nn.Embedding(symbols, width)
        self.write = nn.Linear(width, 5)

    def encode(self, pairs, additive=False, *, initial_state=None, write_mask=None):
        """Ordered delta writes, optionally continuing an existing state.

        A false write mask marks padding, not a symbol observation. Carry is
        differentiable and never modified in place; detach explicitly for TBPTT.
        The same embedding and writer parameters must be used across chunks.
        """
        if pairs.ndim != 3 or pairs.size(-1) != 2 or pairs.dtype != torch.long:
            raise ValueError("expected long symbol pairs shaped [batch, time, 2]")
        if write_mask is not None:
            if (
                write_mask.shape != pairs.shape[:2]
                or write_mask.dtype != torch.bool
                or write_mask.device != pairs.device
            ):
                raise ValueError("expected a Boolean write mask shaped [batch, time]")
            # Inactive payload may contain arbitrary padding IDs.
            pairs = torch.where(write_mask[..., None], pairs, 0)
        e = F.normalize(self.embedding.weight, dim=-1)
        # embedding rejects negative IDs; advanced indexing aliases -1 to
        # the final symbol, turning malformed observations into valid writes.
        keys, values = F.embedding(pairs, e).unbind(2)
        rates = self.score(self.write(keys)).sigmoid()
        if write_mask is not None:
            rates = rates * write_mask[..., None]
        shape = (len(pairs), e.size(1), e.size(1))
        if initial_state is None:
            state = e.new_zeros(shape)
        else:
            if (
                initial_state.shape != shape
                or initial_state.dtype != e.dtype
                or initial_state.device != e.device
            ):
                raise ValueError("carry shape, dtype and device must match the current model")
            state = initial_state
        for k, v, b in zip(keys.unbind(1), values.unbind(1), rates.unbind(1), strict=True):
            k = k.unsqueeze(1)
            residual = v.unsqueeze(1)
            if not additive:
                residual = residual - k.bmm(state)
            state = state + k.transpose(1, 2).bmm(residual * b.unsqueeze(1))
        return state

    def lookup(self, state, q, hops):
        if hops < 1:
            raise ValueError("positive depth required")
        e = F.normalize(self.embedding.weight, dim=-1)
        h = F.embedding(q, e).unsqueeze(1)
        for _ in range(hops):
            logits = 12 * h.bmm(state).squeeze(1) @ e.T
            h = (logits.softmax(-1) @ e).unsqueeze(1)
        return logits


def episode(n, symbols, extra, cycle=False):
    order = torch.rand(n, symbols).argsort(1)
    target = torch.randint(symbols, order.shape)
    if cycle:
        target = order.roll(-1, 1)
    table = torch.zeros_like(order).scatter_(1, order, target)
    keys = torch.randint(symbols, (n, extra))
    # Every prefix record conflicts with the final mapping.
    noise = (table.gather(1, keys) + torch.randint(1, symbols, keys.shape)) % symbols
    pairs = torch.stack((torch.cat([keys, order], 1), torch.cat([noise, target], 1)), 2)
    return pairs, torch.randint(symbols, (n,)), table


def advance(table, q):
    return table.gather(1, q[:, None]).squeeze(1)


def delayed(n):
    # Guarantee all symbols occur. The query is overwritten before a long gap.
    keys = torch.rand(n, 12).argsort(1)
    q = keys[:, 0]
    rest = keys.gather(1, torch.randint(1, 12, (n, 46)))
    stream = torch.cat([keys, q[:, None], rest[:, :3], q[:, None], rest[:, 3:]], 1)
    values = torch.randint(12, stream.shape)
    values[:, 16] = (values[:, 12] + torch.randint(1, 12, (n,))) % 12
    table = torch.empty_like(keys)
    for k, v in zip(stream.T, values.T, strict=True):
        table.scatter_(1, k[:, None], v[:, None])
    return torch.stack([stream, values], 2), q, table


@torch.no_grad()
def evaluate(model, seed, additive):
    torch.manual_seed(seed + 80000)
    scores = {}
    for label, extra, cycle in [
        ("random", 8, False),
        ("long", 48, False),
        ("cycle", 48, True),
        ("delayed", 48, False),
    ]:
        pairs, q, table = delayed(512) if label == "delayed" else episode(512, 12, extra, cycle)
        state = model.encode(pairs, additive)
        truth = q
        scores[label] = {}
        for d in range(1, 33):
            truth = advance(table, truth)
            if d in (1, 2, 4, 8, 16, 32):
                guess = model.lookup(state, q, d).argmax(1)
                scores[label][str(d)] = int((guess == truth).sum())
    return scores


def benchmark(args):
    torch.set_num_threads(1)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(args.seeds):
        for mode in ("frozen", "additive", "single", "joint"):
            torch.manual_seed(seed)
            model = RelationState(args.width).to(args.device)
            opt = torch.optim.Adam(model.parameters(), lr=0.02)
            for _ in range(0 if mode == "frozen" else args.steps):
                pairs, q, table = [t.to(args.device) for t in episode(64, 12, 8)]
                state = model.encode(pairs, mode == "additive")
                y = advance(table, q)
                loss = F.cross_entropy(model.lookup(state, q, 1), y)
                if mode != "single":
                    loss = (
                        loss + F.cross_entropy(model.lookup(state, q, 2), advance(table, y))
                    ) / 2
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.cpu()
            scores = evaluate(model, seed, mode == "additive")
            rows.append({"seed": seed, "mode": mode, "correct": scores})
            if seed == 0 and mode == "joint":
                path = root / "weights.json"
                path.write_text(json.dumps({k: v.tolist() for k, v in model.state_dict().items()}))
                copy = RelationState(args.width)
                copy.load_state_dict(
                    {k: torch.tensor(v) for k, v in json.loads(path.read_text()).items()}
                )
                assert evaluate(copy, seed, False) == scores
    report = {
        "steps": args.steps,
        "width": args.width,
        "device": args.device,
        "torch": torch.__version__,
        "n": 512,
        "parameters": sum(p.numel() for p in model.parameters()),
        "runs": rows,
    }
    (root / "results.json").write_text(json.dumps(report, indent=2) + "\n")
