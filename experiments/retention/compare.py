import json
from pathlib import Path
from statistics import mean

rows = json.loads(Path(__file__).with_name("results.json").read_text())
for policy in sorted({r["policy"] for r in rows}):
    group = [r for r in rows if r["policy"] == policy]
    print(policy)
    for task in ("old", "related", "other"):
        for phase in ("before", "after"):
            data = [r[phase][task] for r in group]
            print(
                task,
                phase,
                data[0][0],
                round(mean(100 * c / n for n, c, b in data), 3),
                round(mean(b for n, c, b in data), 4),
            )
