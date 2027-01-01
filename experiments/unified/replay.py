"""Replay the three repository baselines without writing into frozen archives."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def replay():
    run = runpy.run_path("native/experiments/316/probe.py")["run"]
    data = np.array([list(run(i)) for i in range(2000)], dtype=object)
    result = {
        "probe_2000": {
            f"{c}_{b}_{p}": data[:, j, 3:].astype(float).mean(0).tolist()
            for j, (c, b, p, *_) in enumerate(data[0])
        }
    }
    with TemporaryDirectory() as directory:
        runpy.run_path("experiments/317/fit.py")["run"](32, Path(directory))
        result["fit_32"] = json.loads((Path(directory) / "numeric_cognition.json").read_text())
    raw = subprocess.check_output([sys.executable, "experiments/evidence_calibration/run.py"])
    result["calibration"] = [json.loads(line) for line in raw.splitlines()]
    Path(__file__).with_name("baselines.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    replay()
