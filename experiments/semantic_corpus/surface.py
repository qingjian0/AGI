"""Order-sensitive train-only linear surface baseline for the doc corpus.

A learned bilinear interaction between description/observation byte n-grams
can exploit surface cues without an internal recurrent state. No held labels
are used in fitting or selecting its ridge regularization.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from agi_ai.semantic_corpus import make_groups
from experiments.semantic_corpus.run import counts


def hashed_grams(raw, width):
    result = np.zeros(width)
    for n in (1, 2, 3):
        for i in range(len(raw)-n+1):
            fragment = raw[i:i+n]
            h = int.from_bytes(hashlib.blake2b(fragment, digest_size=8).digest(), "little")
            result[h % width] += 1 if (h//width) % 2 else -1
    norm = np.linalg.norm(result)
    return result/max(1., norm)


def vector(row):
    doc0, rest = row.prompt.split(b"\n0: ", 1)[1].split(b"\n1: ", 1)
    doc1 = rest.split(b"\nInput: ", 1)[0]
    difference = hashed_grams(doc1, 32) - hashed_grams(doc0, 32)
    obs = hashed_grams(row.observation, 32)
    return np.outer(difference, np.append(obs, 1.)).flatten()


def flatten(groups):
    return [x for g in groups for x in g]


def main():
    seen = make_groups("train", 93072, 16)
    train = make_groups("train", 93073, 128, forbidden=[x.prompt for x in flatten(seen)])
    held = make_groups("held", 93071, 16)
    tr = flatten(train)
    x = np.stack([vector(k) for k in tr])
    y = np.array([1. if k.answer == b"1" else -1. for k in tr])
    # Fixed penalty set independently of any held evaluation.
    w = np.linalg.solve(x.T@x + np.eye(x.shape[1])*.5, x.T@y)
    result = {"features": x.shape[1], "train_examples": len(tr), "ridge": .5}
    for split, groups in (("seen_family", seen), ("held", held)):
        report = {}
        for family in sorted({g[0].family for g in groups}):
            rows = flatten([g for g in groups if g[0].family == family])
            logits = np.stack([vector(r) for r in rows])@w
            answers = [b"1" if z > 0 else b"0" for z in logits]
            report[family] = counts([a == r.answer for a, r in zip(answers, rows, strict=True)])
        result[split] = report
    print(json.dumps(result, indent=2))
    Path(__file__).with_name("surface.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
