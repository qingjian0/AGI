"""Run from the repository root with PYTHONPATH=src."""
import json
from pathlib import Path

import numpy as np

from agi_ai.asc import ObjectMemory


def episodes(rng, n, depth, held):
    # Both opcodes receive operands from the same byte alphabet.
    low = 128 if held else 0
    names = rng.random((n, 120)).argsort(axis=1)[:, :depth + 1] + low
    x, y = rng.integers(low, low + 120, size=(2, n))
    y = np.where(x == y, low + (y - low + 1) % 120, y)
    data = np.zeros((n, 1 + 2 * depth, 3), dtype=np.uint8)
    data[:, 0, :] = np.stack((np.full(n, 251), names[:, 0], x), axis=1)
    for i in range(depth):
        data[:, 2*i+1, :] = np.stack((np.full(n, 252), names[:, i+1], names[:, i]), axis=1)
        data[:, 2*i+2, :] = np.stack((np.full(n, 251), names[:, i], y), axis=1)
    return data, names.astype(np.uint8), x.astype(np.uint8), y.astype(np.uint8)


def evaluate(model, seed, depth):
    data, names, x, y = episodes(np.random.default_rng(seed), 128, depth, True)
    query = names[:, -1]
    probs, _, _ = model.forward(data, query)
    correct = probs.argmax(1) == x
    changed = data.copy()
    alt = (128 + (x.astype(int) - 128 + 60) % 120).astype(np.uint8)
    changed[:, 0, 2] = alt
    other = model.forward(changed, query)[0].argmax(1)
    # Swap the value after the first write; then replay the identical suffix.
    snapshot = model.forward(data[:, :1], query)[1]
    rows = np.arange(len(data))
    snapshot[rows, names[:, 0]] = 0
    snapshot[rows, names[:, 0], alt] = 1
    swapped = model.forward(data[:, 1:], query, snapshot=snapshot)[0].argmax(1)
    old = model.forward(data, names[:, 0])[0].argmax(1)
    return dict(depth=depth, n=len(data), correct=int(correct.sum()),
                both=int((correct & (other == alt)).sum()),
                intervened=int((swapped == alt).sum()), overwritten=int((old == y).sum()),
                mean_true_probability=float(probs[rows, x].mean()),
                literal_only=int((names[:, -2] == x).sum()))


def mixed(model, seed):
    """Random read/write order, repeated destinations, no fixed answer position."""
    rng = np.random.default_rng(800000 + seed)
    n, slots = 128, 8
    names = rng.random((n, 120)).argsort(1)[:, :slots] + 128
    rows = np.arange(n)
    values = rng.integers(128, 248, (n, slots))
    initial = values.copy()
    events = []
    for j in range(slots):
        events.append(np.stack((np.full(n, 251), names[:, j], values[:, j]), 1))
    literal = initial.copy()
    for _ in range(64):
        dst, src = rng.integers(slots, size=(2, n))
        copy = rng.random(n) < 0.65
        arg = np.where(copy, names[rows, src], rng.integers(128, 248, n))
        events.append(np.stack((251 + copy, names[rows, dst], arg), 1))
        values[rows, dst] = np.where(copy, values[rows, src], arg)
        literal[rows, dst] = arg
    q = rng.integers(slots, size=n)
    truth = values[rows, q]
    pred = model.forward(np.stack(events, 1).astype(np.uint8),
                         names[rows, q].astype(np.uint8))[0].argmax(1)
    return dict(n=n, correct=int((pred == truth).sum()),
                first_value=int((initial[:, 0] == truth).sum()),
                literal_only=int((literal[rows, q] == truth).sum()))


def main():
    results = []
    for seed in (13, 29, 47):
        rng = np.random.default_rng(seed)
        model = ObjectMemory(seed)
        losses = []
        for step in range(120):
            depth = int(rng.integers(1, 5))
            data, names, x, y = episodes(rng, 32, depth, False)
            latest = rng.random(len(data)) < 0.5
            query = np.where(latest, names[:, 0], names[:, -1])
            losses.append(model.update(data, query, np.where(latest, y, x), 0.5))
        results.append(dict(seed=seed, mixed=mixed(model, seed), initial_loss=losses[0], final_loss=losses[-1],
                            opcode_logits=model.logits[251:253].tolist(),
                            held=[evaluate(model, 90000 + seed + 1000*d, d)
                                  for d in (1, 4, 12, 48, 96)]))
    Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
