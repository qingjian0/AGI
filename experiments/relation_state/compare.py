import json
from pathlib import Path
from statistics import mean

data = json.loads(Path(__file__).with_name("results.json").read_text())
print("parameters", data["parameters"])
for mode in ("frozen", "additive", "single", "joint"):
    runs = [r["correct"] for r in data["runs"] if r["mode"] == mode]
    for panel in runs[0]:
        print(
            mode,
            panel,
            [round(mean(r[panel][d] for r in runs) * 100 / data["n"], 3) for d in runs[0][panel]],
        )
