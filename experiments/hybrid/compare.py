"""Compare with train-only suffix counts; pairs are seeds, not independent files."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).parent
src = Path("src/agi_ai")
counts = defaultdict(Counter)
for filename in ("cognition", "composition", "world_model", "numeric_cognition"):
    data = (src / (filename + ".py")).read_bytes()
    for i in range(68, len(data)):
        for length in range(9):
            counts[data[i - length : i]][data[i]] += 1


def backoff(paths):
    n = correct = outside = 0
    for path in paths:
        data = path.read_bytes()
        for i in range(68, len(data)):
            n += 1
            for length in range(8, -1, -1):
                c = counts.get(data[i - length : i])
                if c:
                    if c.most_common(1)[0][0] == data[i]:
                        correct += 1
                        outside += int(data[i] not in data[i - 64 : i])
                    break
    return n, correct, outside


runs = json.loads((root / "results.json").read_text())["runs"]
for key, paths in [
    ("code_breakdown", [src / "evidence_calibration.py"]),
    (
        "transfer_tests",
        [
            Path("tests/test_" + name + ".py")
            for name in (
                "cognition",
                "composition",
                "world_model",
                "numeric_cognition",
                "evidence_calibration",
            )
        ],
    ),
]:
    n, correct, outside = backoff(paths)
    rows = [r[key] for r in runs]
    assert all(row["n"] == n for row in rows)
    missing = n - rows[0]["copyable"]
    print(key, n, missing, "backoff", correct / n, outside / missing)
    for label in ("local", "generated", "equal", "hybrid"):
        acc = [row[label][0] / n for row in rows]
        print(label, mean(acc), stdev(acc), mean(row[label][1] / missing for row in rows))

for name in ("code", "tests", "init"):
    results = [r["long_memory"][name] for r in runs]
    print(
        name,
        results[0]["n"],
        {
            method: mean(r[method] / r["n"] for r in results)
            for method in ("suffix", "local", "equal", "fusion")
        },
    )
