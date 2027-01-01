"""Average paired accuracy and bits per byte over seeds, separately per split."""

import json
from pathlib import Path
from statistics import mean

runs = json.loads(Path(__file__).with_name("results.json").read_text())["runs"]
for name in runs[0]["long_memory"]:
    group = [r["long_memory"][name] for r in runs]
    print(name, group[0]["n"])
    for m in ("fusion", "constant", "dynamic"):
        print(
            m,
            round(100 * mean(r[m] / r["n"] for r in group), 3),
            round(mean(r[m + "_bpb"] for r in group), 4),
        )
    print("wins over fixed", sum(r["dynamic"] > r["fusion"] for r in group))
