import json
from pathlib import Path
from statistics import mean

report = json.loads(Path(__file__).with_name("results.json").read_text())
for width in sorted({r["width"] for r in report["runs"]}):
    scores = [s for r in report["runs"] if r["width"] == width for s in r["scores"]]
    for panel in ("cycle", "random", "gap"):
        for n in (12, 16, 32, 64, 128, 256):
            row = []
            for banks, mode in [(1, "soft"), (1, "hard"), (4, "hard"), (16, "hard")]:
                group = [
                    s[mode]
                    for s in scores
                    if s["panel"] == panel and s["active"] == n and s["banks"] == banks
                ]
                row.append(
                    [round(100 * mean(col) / report["n"], 2) for col in zip(*group, strict=True)]
                )
            print(width, panel, n, *row)
