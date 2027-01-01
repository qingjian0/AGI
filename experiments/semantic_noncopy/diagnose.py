"""Verify archived weights and report old held synthetic tasks with one-byte answers."""
import hashlib
import inspect
import json
import math
import platform
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData
from experiments.semantic_noncopy.run import APIS, TRAIN, Call, NumericSequence, evaluate


def shortcut_audit():
    """Unseen three-digit first argument, cross-operand swap, balanced a-order agreement."""
    out = {}
    for name in TRAIN:
        strata = [[], []]
        for a in range(100, 1000):
            for b in range(2, 10):
                # Move the units digit across operand boundary, retaining all input bytes.
                c, d = a//10*10+b, a%10
                if c <= a or d < 2:
                    continue
                p, q = Call(name, a, b), Call(name, c, d)
                if p.value() == q.value() or not (p.missing_digit() and q.missing_digit()):
                    continue
                strata[int(p.value() < q.value())].append((p, q))
        if min(map(len, strata)) < 12:
            continue
        rng = random.Random(911)
        for group in strata:
            rng.shuffle(group)
        pairs = strata[0][:12] + strata[1][:12]
        rng.shuffle(pairs)
        out[name] = [p for pair in pairs for p in pair]
    return out


def main():
    torch.set_num_threads(1)
    directory = Path(__file__).parent
    record = json.loads((directory/"results.json").read_text())
    data = SequenceData(800)
    result = {
        "source_docs": {k: {"module": v.__module__, "doc_sha256": hashlib.sha256(
            inspect.getdoc(v).encode()).hexdigest()} for k,v in APIS.items()},
        "python": platform.python_version(), "torch": str(torch.__version__),
        "task_scope": "Held one-byte synthetic memory/correction and API Boolean classification; not free text",
        "rows": [],
    }
    audit = shortcut_audit()
    for row in record["results"]:
        path = directory/row["weights"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        model = NumericSequence().eval()
        with np.load(path, allow_pickle=False) as z:
            model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
        scores = {}
        with torch.no_grad():
            for task in ("semantic", "memory", "correction"):
                x, y, mask = data.batch(task, split="held", batch_size=128, rng=random.Random(816))
                logits = model(x)[mask]
                scores[task] = {"correct": int((logits.argmax(-1)==y[mask]).sum()),
                                "n": int(mask.sum()),
                                "bpb": float(F.cross_entropy(logits,y[mask]))/math.log(2)}
        panels = {}
        for name, panel in row["panels"].items():
            examples = panel["examples"]
            novel = [bool(set(bytes.fromhex(e["generated"])) &
                          (set(b"0123456789")-set(e["prompt"].encode()))) for e in examples]
            valid = [bytes.fromhex(e["generated"]).endswith(b"\n") and
                     bytes.fromhex(e["generated"])[:-1].isdigit() for e in examples]
            panels[name] = {"novel_digit_generated": sum(novel), "valid_integer": sum(valid),
                            "count": len(examples)}
        result["rows"].append({"seed":row["seed"], "structural":row["structural"],
                               "scores":scores, "panels":panels,
                               "first_operand_order_correct": {
                                   k: sum((int(e["prompt"].split("(")[-1].split(",")[0]) >
                                           int(f["prompt"].split("(")[-1].split(",")[0])) ==
                                          (int(e["answer"]) > int(f["answer"]))
                                          for e,f in zip(v["examples"][::2],v["examples"][1::2]))
                                   for k,v in row["panels"].items()},
                               "balanced_cross_operand_audit": {
                                   k: evaluate(model,v) for k,v in audit.items()}})
    (directory/"diagnostic.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
