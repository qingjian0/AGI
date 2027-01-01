"""Paired seed analysis conditional on this corpus, not independent documents.
Normal approximation for 80% power, two-sided alpha=.05, one contrast at a time.
"""

import json
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).parent
runs = json.loads((root / "results.json").read_text())["runs"]
for task, a, b in [
    ("memory", "trained", "last_match"),
    ("memory", "trained", "fixed"),
    ("shift", "reoriented", "trained"),
    ("shift", "reoriented_wrong90", "wrong_confident"),
    ("code", "trained", "fixed"),
]:
    d = [r[task][a] - r[task][b] for r in runs]
    se = stdev(d) / len(d) ** 0.5
    print(
        task,
        a,
        b,
        "delta",
        mean(d),
        "approx95",
        mean(d) - 1.96 * se,
        mean(d) + 1.96 * se,
        "MDE80",
        2.8 * se if se else None,
    )
