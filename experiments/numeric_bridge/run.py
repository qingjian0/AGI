"""Reproduce conditional coordinate-to-raw-role integration."""
import json
from pathlib import Path

import numpy as np

from agi_ai.numeric_bridge import Bridge, SpanRoles, features
from agi_ai.numeric_cognition import Mapping, Observation
from agi_ai.raw_numeric import READ, STRUCT, VALUE, WRITE
from agi_ai.sequential_evidence import Calibration


def encode(value, mapping):
    neg = value < 0
    value = abs(value)
    result = bytearray()
    base = len(mapping.symbols)
    while True:
        value, d = divmod(value, base)
        result.append(mapping.symbols[mapping.values.index(d)])
        if value == 0:
            break
    return (b"-" if neg else b"") + bytes(reversed(result))


def generate(rng, mapping, long=False, dense=False, overlap=False):
    names = []
    length = int(rng.integers(2, 5) if not long else rng.integers(8, 14))
    chars = list(mapping.symbols) if overlap else list(b"abcdefghijklmnopqrstuvwxyz")
    while len(names) < 4:
        name = bytes(rng.choice(chars, length).tolist())
        if name not in names:
            names.append(name)
    # All values are generated independently from names; repeated assignment.
    vals = [int(rng.integers(10**4 if not long else 10**14)) for _ in range(5)]
    keys = names + [names[0]]
    op = b"+" if rng.random() < .5 else b"-"
    a, b = names[0], names[1]
    pieces, labels = [], []
    for key, val in zip(keys, vals, strict=True):
        pieces.extend([key, b"=", encode(val, mapping), b";"])
        labels.extend([WRITE, STRUCT, VALUE, STRUCT])
    pieces.extend([a, op, b])
    labels.extend([READ, STRUCT, READ])
    spacer = [b"", b" ", b"\n\t ", b" " * 5] if dense else [b"", b" "]
    spaces = [spacer[int(rng.integers(len(spacer)))] for _ in pieces]
    raw = b"".join(space + piece for space, piece in zip(spaces, pieces, strict=True))
    swapped = pieces[:-3] + [b, op, a]
    counter = b"".join(space + piece for space, piece in zip(spaces, swapped, strict=True))
    assert sorted(raw) == sorted(counter)
    truth = encode(vals[4] + (vals[1] if op == b"+" else -vals[1]), mapping)
    reverse = encode(vals[1] + (vals[4] if op == b"+" else -vals[4]), mapping)
    return raw, pieces, labels, truth, counter, reverse


def evaluate(bridge, model, raw, truth, context=True):
    try:
        return int(bridge.execute(raw, model, contextual=context) == truth), 0
    except ValueError:
        return 0, 1


def main():
    rows = []
    target = Path(__file__).parent
    for seed in (13, 29, 47):
        rng = np.random.default_rng(seed)
        train_map = Mapping(b"0123456789", tuple(rng.permutation(10).tolist()))
        train = [generate(rng, train_map) for _ in range(200)]
        y = np.concatenate([e[2] for e in train])
        models = {}
        for context in (True, False):
            m = SpanRoles(seed)
            x = np.concatenate([features(e[1], train_map.symbols, context) for e in train])
            m.fit(x, y, seed=seed)
            models[context] = m
        np.savez_compressed(target / f"weights_{seed}.npz",
                            full=models[True].weights, no_context=models[False].weights)
        test = np.random.default_rng(seed + 10000)
        for regime, symbols, long, dense, overlap in (
            ("same_alphabet", b"0123456789", False, False, False),
            ("renamed_unseen", b"ABCDEFGH", True, True, False),
            ("fully_overlapping", b"ABCDEFGH", True, True, True),
            ("new_radix", b"JKLMN", True, True, True),
        ):
            mapping = Mapping(symbols, tuple(test.permutation(len(symbols)).tolist()))
            def observe(q, mapping=mapping):
                return Observation(q, *mapping.predict(q))
            bridge = Bridge.discover(symbols, observe, Calibration(0, 0))
            examples = [generate(test, mapping, long, dense, overlap) for _ in range(150)]
            result = {"seed": seed, "regime": regime, "n": len(examples),
                      "discovery_observations": bridge.discovery.observations}
            for name, model, context in (("full", models[True], True),
                                         ("no_context", models[False], False),
                                         ("exact", None, True)):
                scores = [evaluate(bridge, model, e[0], e[3], context) for e in examples]
                counter_scores = [evaluate(bridge, model, e[4], e[5], context) for e in examples]
                result[name] = {"correct": sum(s[0] for s in scores),
                                "rejected": sum(s[1] for s in scores),
                                "pair_correct": sum(a[0] and b[0] for a, b in zip(
                                    scores, counter_scores, strict=True)),
                                "changed_pair_correct": sum(a[0] and b[0] and e[3] != e[5]
                                                            for a, b, e in zip(
                                                                scores, counter_scores, examples,
                                                                strict=True))}
            result["changed_pairs"] = sum(e[3] != e[5] for e in examples)
            rows.append(result)
        # Same bytes but swapped latest assignment and queried name;
        # independent invalid cases include overlapping alphabet domain ambiguity.
        invalid = [b"aa=A;bb=B;aa*bb", b"aa=A;bb=B;aa+cc", b"aa=A;bb=B;a a+bb",
                   b"aa=A A;bb=B;aa+bb", b"aa==A;bb=B;aa+bb", b"aa=A;bb=B;aa++bb"]
        invalid_bridge = Bridge.discover(b"AB", lambda q: Observation(
            q, *Mapping(b"AB", (0, 1)).predict(q)), Calibration(0, 0))
        assert all(evaluate(invalid_bridge, models[True], raw, b"!")[1] for raw in invalid)
    (target / "results.json").write_text(json.dumps({"updates": 1440, "rows": rows,
                                                      "invalid_reject": 18}, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
