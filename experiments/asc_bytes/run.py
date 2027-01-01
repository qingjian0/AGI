"""Reproduce the ASC-1 CPU pilot with PYTHONPATH=src."""
import json
from pathlib import Path
from random import Random

from agi_ai.asc_bytes import fit_reader, predict, read_events

ROOT = Path(__file__).parent


def render(records, query, rng, separator=b";"):
    trace = []

    def emit(token, action):
        trace.extend((byte, action) for byte in token)

    def gap():
        emit(b" " * rng.randrange(3), "skip")

    for op, dst, arg in records:
        gap()
        emit(dst, "dst")
        gap()
        emit(b"=", "assign")
        gap()
        emit(arg, "literal" if op == 251 else "src")
        gap()
        emit(separator, "commit")
    gap()
    emit(b"?", "ask")
    gap()
    emit(query, "query")
    return trace


def cases(seed, depth, held):
    rng = Random(seed)
    alphabet = b"abcdefgh"
    prefix = b"aa" if held else b""
    width = 4 if held else 2
    names = [prefix + bytes(alphabet[i] for i in
             [(n // 8**j) % 8 for j in range(width)]) for n in
             rng.sample(range(8**width), depth + 3)]
    left, right, distractor, *chain = names
    x, y, z = (bytes([i]) for i in rng.sample(range(48, 58), 3))
    base = [(251, left, x), (251, right, y)]
    rng.shuffle(base)
    for source, answer in ((left, x), (right, y)):
        records = base.copy()
        for dst in chain:
            records.append((252, dst, source))
            records.append((251, source, z))
            records.append((251, distractor, z))
            source = dst
        yield records, chain[-1], answer[0]


def panel(reader, logits, seed, depth, separator):
    totals = dict(pairs=64, parsed=0, correct=0, wrong=0, reject=0,
                  both=0, first_only=0, live_links=0)
    for i in range(totals["pairs"]):
        key = 1000000 * seed + 1000 * depth + i
        hits = 0
        for events, query, truth in cases(key, depth, True):
            # Same spacing on both members. Only the first copy source differs.
            trace = render(events, query, Random(key + 901), separator)
            data = bytes(b for b, _ in trace)
            totals["parsed"] += read_events(data, reader) == (events, query)
            answer = predict(data, reader, logits)
            hits += answer == truth
            outcome = "reject" if answer is None else "correct" if answer == truth else "wrong"
            totals[outcome] += 1
            for mode in ("first_only", "live_links"):
                totals[mode] += predict(data, reader, logits, **{mode: True}) == truth
        totals["both"] += hits == 2
    return totals


def mixed(reader, logits, seed):
    rng = Random(90000000 + seed)
    scores = dict(n=256, correct=0, reject=0, last_literal=0, parsed=0)
    for _ in range(scores["n"]):
        names = [b"aa" + bytes([97 + k // 8, 97 + k % 8]) for k in rng.sample(range(64), 8)]
        slots = {}
        records = []
        for name in names + rng.choices(names, k=64):
            if len(slots) == 8 and rng.random() < 0.65:
                src = rng.choice(names)
                records.append((252, name, src))
                slots[name] = slots[src]
            else:
                literal = rng.randrange(48, 58)
                records.append((251, name, bytes([literal])))
                slots[name] = literal
        query = rng.choice(names)
        data = bytes(b for b, _ in render(records, query, rng))
        answer = predict(data, reader, logits)
        scores["parsed"] += read_events(data, reader) == (records, query)
        scores["correct"] += answer == slots[query]
        scores["reject"] += answer is None
        scores["last_literal"] += literal == slots[query]
    return scores


def main():
    previous = json.loads((ROOT.parent / "asc/results.json").read_text())
    rows = []
    for row in previous:
        seed = row["seed"]
        rng = Random(seed)
        traces = [render(events, q, rng) for i in range(256)
                  for events, q, _ in cases(seed * 10000 + i, 1 + i % 4, False)]
        reader = fit_reader(traces)
        weights = row["opcode_logits"]
        rows.append(dict(seed=seed, reader=reader, opcode_logits=weights,
                         mixed=mixed(reader, weights, seed),
                         training_bytes=sum(map(len, traces)),
                         held={d: panel(reader, weights, seed, d, b";")
                               for d in (1, 4, 12, 48, 96)},
                         changed_separator=panel(reader, weights, seed, 4, b"|")))
    (ROOT / "results.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
