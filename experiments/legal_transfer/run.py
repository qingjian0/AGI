"""Continual adaptation from Python code to locally installed license text."""

import hashlib
import json
from pathlib import Path

import torch

from agi_ai.auto_writer import AutoWriter
from agi_ai.core import graph, rules
from experiments.continual_stdlib.run import byte_score
from experiments.partitioned_core.run import loss
from experiments.stdlib_joint.run import corpus, score

ROOT = Path(__file__).parent


def data():
    base = Path("/usr/share/common-licenses")
    raw = {
        k: (base / k).read_bytes()
        for k in ("Apache-2.0", "GPL-3", "CC0-1.0", "MPL-2.0")
    }
    seen = {
        raw[k][i : i + 10]
        for k in ("Apache-2.0", "GPL-3")
        for i in range(len(raw[k]) - 10)
    }
    train = torch.cat(
        [
            torch.frombuffer(bytearray(raw[k]), dtype=torch.uint8).unfold(0, 11, 1)
            for k in ("Apache-2.0", "GPL-3")
        ]
    )
    held = {
        k: torch.tensor(
            [
                list(raw[k][i : i + 11])
                for i in range(len(raw[k]) - 10)
                if raw[k][i : i + 10] not in seen
            ]
        )
        for k in ("CC0-1.0", "MPL-2.0")
    }
    return train, held, {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()}


@torch.no_grad()
def evaluate(model, held):
    result = {}
    for k, w in held.items():
        model.task = 0
        result[k] = byte_score(model, w)
    return result


def main():
    torch.set_num_threads(1)
    old, old_test, _ = corpus()
    new, held, hashes = data()
    initial = json.loads(
        Path("experiments/continual_stdlib/joint_replay.json").read_text()
    )
    sample = old[
        torch.randint(len(old), (8192,), generator=torch.Generator().manual_seed(555))
    ]
    rows = []
    for seed in (301, 302, 303):
        for mode in ("frozen", "new", "replay", "joint"):
            model = AutoWriter(24)
            model.load_state_dict({k: torch.tensor(v) for k, v in initial.items()})
            opt = torch.optim.Adam(model.parameters(), lr=0.003)
            torch.manual_seed(seed)
            for _ in range(100):
                n = new[torch.randint(len(new), (64,))].long()
                o = old[torch.randint(len(old), (16,))].long()
                edges, nodes, kind = graph(32, 3)
                b = torch.arange(32)
                pos = torch.randint(4, (32,))
                g = (
                    edges,
                    nodes[b, pos],
                    kind,
                    nodes[b, (pos + 1).clamp_max(3)],
                    (pos == 3).float(),
                )
                r = rules(32)
                if mode == "frozen":
                    continue
                objective = loss(model, 0, n if mode == "new" else n[:48])
                if mode != "new":
                    objective = 0.75 * objective + 0.25 * loss(model, 0, o)
                if mode == "joint":
                    objective = objective + loss(model, 1, g) + loss(model, 2, r)
                opt.zero_grad()
                objective.backward()
                opt.step()
            result = score(model, old_test, 101)
            result["legal"] = evaluate(model, held)
            with torch.no_grad():
                result["old_seen_bpb"] = byte_score(model, sample)
            rows.append({"seed": seed, "mode": mode, **result})
    (ROOT / "results.json").write_text(
        json.dumps({"source": hashes, "rows": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
