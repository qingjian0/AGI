"""Pool by target count, not file count."""

import json
from pathlib import Path

report = json.loads(Path(__file__).with_name("pruned.json").read_text())
rows = list(report["splits"].values())
n = sum(r["n"] for r in rows)
print("targets", n, "dictionary/compact/offset bytes", report["bytes"])
for threshold in ("1", "2", "4", "8"):
    metrics = [r["scores"][threshold] for r in rows]
    correct = sum(m["correct"] for m in metrics)
    bpb = sum(m["bpb"] * r["n"] for m, r in zip(metrics, rows, strict=True)) / n
    print(
        threshold,
        metrics[0]["bytes"],
        correct,
        round(100 * correct / n, 3),
        round(bpb, 5),
        round(sum(m["read_seconds"] for m in metrics), 2),
    )
