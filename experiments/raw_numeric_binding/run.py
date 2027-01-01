"""Matched 3-seed supervised lexical/span learning and raw execution validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from agi_ai.numeric_cognition import Mapping
from agi_ai.raw_numeric import (
    BOUNDARY,
    DIGIT,
    EQUAL,
    MINUS,
    NAME,
    PLUS,
    READ,
    SEMICOLON,
    SPACE,
    STRUCT,
    VALUE,
    WRITE,
    RawNumeric,
    Span,
    binding_features,
    execute_spans,
    role_features,
    shared_reader,
    softmax,
)

BASE = Mapping(b"0123456789", tuple(range(10)))
SEEDS = (271, 349, 503)


def make(rng, *, long=False, dense=False, overwrite=False, unknown=False):
    n = int(rng.integers(2, 5) if not long else rng.integers(5, 9))
    names = []
    while len(names) < n:
        length = int(rng.integers(2, 6) if not long else rng.integers(7, 13))
        name = bytes(rng.integers(ord("a"), ord("z") + 1, length).tolist())
        if name not in names:
            names.append(name)
    a, b = rng.choice(names, 2, replace=False)
    a, b = bytes(a), bytes(b)
    digits = 4 if not long else 32
    values = {k: str(int(rng.integers(0, 10 ** min(digits, 8)))).encode() for k in names}
    if long:
        for k in names:
            values[k] = bytes(rng.integers(48, 58, int(rng.integers(9, digits + 1))).tolist())
    pairs = list(values.items())
    if overwrite:
        k = a
        v = str(int(values[k]) + 123).encode()
        pairs.append((k, v))
        values[k] = v
    op = bytes(rng.choice([b"+", b"-"]))
    if unknown:
        op = bytes(rng.choice([b"*", b"/", b"%", b"^", b"**"]))
    kinds, roles, raw, labels = [], [], bytearray(), []

    def emit(token, kind, role):
        space = rng.choice([b"", b" ", b"\t", b"\n"] if not dense else
                           [b"", b"  ", b"\t\n ", b" " * 6])
        raw.extend(space)
        labels.extend([SPACE] * len(space))
        raw.extend(token)
        labels.extend([kind] * len(token))
        kinds.append(Span(kind, token))
        roles.append(role)

    for key, value in pairs:
        emit(key, NAME, WRITE)
        emit(b"=", EQUAL, STRUCT)
        emit(value, DIGIT, VALUE)
        emit(b";", SEMICOLON, STRUCT)
    emit(a, NAME, READ)
    emit(op, BOUNDARY if unknown else PLUS if op == b"+" else MINUS, STRUCT)
    emit(b, NAME, READ)
    truth = str(int(values[a]) + (1 if op == b"+" else -1) * int(values[b])).encode()
    return bytes(raw), labels, kinds, roles, truth


def fit(seed, examples, *, contextual=True):
    model = RawNumeric(seed)
    rng = np.random.default_rng(seed + 100000)
    byte_ids = np.concatenate([np.frombuffer(e[0], dtype=np.uint8) for e in examples])
    byte_y = np.concatenate([e[1] for e in examples])
    role_x = np.concatenate([role_features(e[2], contextual) for e in examples])
    role_y = np.concatenate([e[3] for e in examples])
    model.seen[np.unique(byte_ids)] = True
    # Uniform sample among unique seen byte types rather than over-weight whitespace.
    by_byte = {int(x): int(y) for x, y in zip(byte_ids, byte_y, strict=True)}
    ids = np.array(sorted(by_byte))
    target = np.array([by_byte[i] for i in ids])
    assert np.equal(np.array([by_byte[int(x)] for x in byte_ids]), byte_y).all()
    losses = []
    for step in range(240):
        p = softmax(model.lex[ids])
        lx = float(-np.log(p[np.arange(len(ids)), target]).mean())
        p[np.arange(len(ids)), target] -= 1
        model.lex[ids] -= (3.0 / len(ids)) * p
        batch = rng.integers(len(role_y), size=128)
        x, y = role_x[batch], role_y[batch]
        p = softmax(x @ model.role)
        lr = float(-np.log(p[np.arange(len(x)), y]).mean())
        p[np.arange(len(x)), y] -= 1
        model.role -= 0.8 * x.T @ p / len(x)
        if step in (0, 59, 119, 239):
            losses.append([step + 1, lx, lr])
    return model, losses


def outcome(model, ex, contextual=True, oracle=False, reader=None):
    raw, _labels, tokens, roles, truth = ex
    try:
        if oracle:
            result = execute_spans(tokens, roles, BASE)
        else:
            result = model.execute(raw, BASE, contextual=contextual, reader=reader)
        return result == truth, result.decode()
    except ValueError:
        return False, None


def counterfactual(ex):
    raw, labels, tokens, roles, _ = ex
    # Replace one digit of the newest matching lhs assignment. Preserve length and syntax.
    lhs = tokens[-3].raw
    pos = max(i for i in range(0, len(tokens) - 3, 4) if tokens[i].raw == lhs)
    old = tokens[pos + 2].raw
    new = old[:-1] + bytes([48 + ((old[-1] - 48 + 1) % 10)])
    starts = []
    previous = SPACE
    for i, label in enumerate(labels):
        if label != SPACE and (label != previous or label not in (NAME, DIGIT)):
            starts.append(i)
        previous = label
    start = starts[pos + 2]
    changed = raw[:start] + new + raw[start + len(old):]
    updated = [Span(t.kind, t.raw) for t in tokens]
    updated[pos + 2] = Span(DIGIT, new)
    values = {updated[i].raw: int(updated[i + 2].raw) for i in range(0, len(updated) - 3, 4)}
    a, op, b = updated[-3:]
    truth = str(values[a.raw] + (1 if op.raw == b"+" else -1) * values[b.raw]).encode()
    return changed, labels, updated, roles, truth


def train_reader(seed, examples):
    import torch

    from agi_ai.unified import UnifiedModel

    torch.manual_seed(seed)
    model = UnifiedModel()
    optim = torch.optim.Adam(model.parameters(), lr=0.025)
    rng = np.random.default_rng(seed + 300000)
    buckets = {}
    for ex in examples:
        tokens = ex[2]
        records = [(tokens[i].raw, tokens[i + 2].raw) for i in range(0, len(tokens) - 3, 4)]
        for query in (tokens[-3].raw, tokens[-1].raw):
            x = binding_features(records, query)
            target = max(i for i, row in enumerate(x) if row[0])
            buckets.setdefault(len(records), []).append((x, target))
    losses = []
    for step in range(240):
        group = buckets[int(rng.choice(list(buckets)))]
        batch = [group[i] for i in rng.integers(len(group), size=32)]
        x = torch.tensor([a for a, _ in batch], dtype=torch.float32)
        targets = torch.tensor([b for _, b in batch])
        ids = torch.arange(x.size(1)).expand(len(x), -1)
        probs = model(x, ids, x.size(1))
        loss = -probs.gather(1, targets[:, None]).clamp_min(1e-9).log().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        if step in (0, 59, 119, 239):
            losses.append([step + 1, float(loss.detach())])
    return model.eval(), losses


def fixed_similarity(features):
    scores = [row[0] for row in features]
    return scores.index(max(scores))


def invalid_cases(model, learned_reader):
    cases = {
        "unseen_uppercase": b"AA=12;bb=34;AA+bb",
        "unseen_digit_symbol": b"aa=12;bb=3#;aa+bb",
        "split_name": b"aa=12;bb=34;a a+bb",
        "split_number": b"aa=1 2;bb=34;aa+bb",
        "undefined_name": b"aa=12;bb=34;cc+bb",
        "missing_operator": b"aa=12;bb=34;aa bb",
        "unsupported_nesting": b"aa=12;bb=34;(aa+bb)",
        "malformed_double_equals": b"aa==12;bb=34;aa+bb",
    }
    out = {}
    for name, raw in cases.items():
        try:
            pred = model.execute(raw, BASE, reader=learned_reader)
        except ValueError:
            pred = None
        out[name] = pred is None
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import torch

    from agi_ai.unified import HybridModel

    torch.set_num_threads(1)
    hybrid = HybridModel()
    prior_path = Path(__file__).parent.parent / "hybrid" / "weights.json"
    hybrid.load_state_dict({k: torch.tensor(v) for k, v in json.loads(prior_path.read_text()).items()})
    prior_reader = shared_reader(hybrid.eval())
    rows, metrics = [], []
    for seed in SEEDS:
        start = perf_counter()
        rng = np.random.default_rng(seed)
        train = [make(rng, overwrite=(i % 5 == 0)) for i in range(320)]
        model, losses = fit(seed, train)
        ablation, abloss = fit(seed, train, contextual=False)
        reader, reader_losses = train_reader(seed, train)
        learned_reader = shared_reader(reader)
        torch.save(reader.state_dict(), args.output / f"reader_{seed}.pt")
        model.save(args.output / f"model_{seed}.npz")
        ablation.save(args.output / f"no_context_{seed}.npz")
        # Independent data RNG, split by length for OOD names; training never sees unknown operators.
        test_rng = np.random.default_rng(seed + 90000)
        for regime, kwargs in (
            ("iid", {}),
            ("long_names_values", {"long": True}),
            ("joint_long_dense_overwrite", {"long": True, "dense": True, "overwrite": True}),
            ("unknown_operators", {"long": True, "dense": True, "unknown": True}),
        ):
            stats = {}
            for method in ("learned", "no_context", "oracle_roles", "shared_reader", "fixed_similarity", "prior_hybrid"):
                stats[method] = {"n": 200, "correct": 0, "pair_correct": 0, "reject": 0}
            for i in range(200):
                ex = make(test_rng, **kwargs)
                cf = counterfactual(ex)
                for method, fitted, context, oracle, callback in (
                    ("learned", model, True, False, None),
                    ("no_context", ablation, False, False, None),
                    ("oracle_roles", model, True, True, None),
                    ("shared_reader", model, True, False, learned_reader),
                    ("prior_hybrid", model, True, False, prior_reader),
                    ("fixed_similarity", model, True, False,
                     fixed_similarity),
                ):
                    ok, pred = outcome(fitted, ex, context, oracle, callback)
                    changed, new = outcome(fitted, cf, context, oracle, callback)
                    if regime == "unknown_operators":
                        ok, changed = pred is None, new is None
                    stats[method]["correct"] += int(ok)
                    stats[method]["pair_correct"] += int(ok and changed)
                    stats[method]["reject"] += int(pred is None)
                    rows.append({"seed": seed, "regime": regime, "episode": i, "method": method,
                                     "raw": ex[0].decode(), "raw_cf": cf[0].decode(),
                                     "truth": "REJECT" if regime == "unknown_operators" else ex[-1].decode(),
                                     "truth_cf": "REJECT" if regime == "unknown_operators" else cf[-1].decode(),
                                     "pred": pred, "pred_cf": new})
            metrics.append({"seed": seed, "regime": regime, "stats": stats})
        metrics.append({"seed": seed, "losses": losses, "ablation_losses": abloss,
                            "updates": 480, "params": model.lex.size + model.role.size,
                            "reader_updates": 240, "reader_params": sum(p.numel() for p in reader.parameters()),
                            "reader_losses": reader_losses, "invalid_cases": invalid_cases(model, learned_reader),
                            "train_programs": len(train), "seconds": perf_counter() - start})
    (args.output / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.output / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
