"""Sequential adaptation of one jointly trained Core checkpoint."""

import hashlib
import json
import math
import sysconfig
from pathlib import Path

import torch

from agi_ai.auto_writer import AutoWriter
from agi_ai.core import graph, rules
from experiments.partitioned_core.run import loss
from experiments.stdlib_joint.run import TEST, TRAIN, corpus, score

ROOT = Path(__file__).parent
NEW_TRAIN = ["csv", "ipaddress"]
NEW_TEST = ["pprint"]


def new_data():
    root = Path(sysconfig.get_path("stdlib"))
    raw = {k: (root / (k + ".py")).read_bytes() for k in NEW_TRAIN + NEW_TEST}
    seen = {
        v[i : i + 10]
        for k in TRAIN + NEW_TRAIN
        for v in [(root / (k + ".py")).read_bytes()]
        for i in range(len(v) - 10)
    }
    train = torch.cat(
        [
            torch.frombuffer(bytearray(raw[k]), dtype=torch.uint8).unfold(0, 11, 1)
            for k in NEW_TRAIN
        ]
    )
    v = raw["pprint"]
    held = torch.tensor(
        [list(v[i : i + 11]) for i in range(len(v) - 10) if v[i : i + 10] not in seen]
    )
    return train, held, {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()}


def byte_score(m, windows):
    m.task = 0
    return (
        sum(float(loss(m, 0, w.long()).detach()) * len(w) for w in windows.split(512))
        / len(windows)
        / math.log(2)
    )


@torch.no_grad()
def evaluate(m, old, new):
    result = score(m, old, 101)
    result["new_bpb"] = byte_score(m, new)
    return result


def main():
    torch.set_num_threads(1)
    old_train, old_test, hashes = corpus()
    new_train, new_test, new_hashes = new_data()
    initial = json.loads(Path("experiments/stdlib_joint/AutoWriter.json").read_text())
    rows = []
    generator = torch.Generator().manual_seed(555)
    old_sample = old_train[torch.randint(len(old_train), (8192,), generator=generator)]
    for seed in (201, 202, 203):
        for mode in ("frozen", "new", "replay", "joint_replay"):
            m = AutoWriter(24)
            m.load_state_dict({k: torch.tensor(v) for k, v in initial.items()})
            opt = torch.optim.Adam(m.parameters(), lr=0.003)
            torch.manual_seed(seed)
            curve = []
            if mode != "frozen":
                for step in range(100):
                    new = new_train[torch.randint(len(new_train), (64,))].long()
                    old = old_train[torch.randint(len(old_train), (64,))].long()
                    edges, nodes, k = graph(32, 3)
                    b = torch.arange(32)
                    pos = torch.randint(4, (32,))
                    g = (
                        edges,
                        nodes[b, pos],
                        k,
                        nodes[b, (pos + 1).clamp_max(3)],
                        (pos == 3).float(),
                    )
                    r = rules(32)
                    # Draw the same records for every arm.
                    objective = loss(m, 0, new if mode == "new" else new[:48])
                    if mode != "new":
                        objective = objective * 0.75 + 0.25 * loss(m, 0, old[:16])
                    if mode == "joint_replay":
                        objective = objective + loss(m, 1, g) + loss(m, 2, r)
                    opt.zero_grad()
                    objective.backward()
                    opt.step()
                    if step % 20 == 0:
                        curve.append(float(objective.detach()))
            result = evaluate(m, old_test, new_test)
            result["old_training_sample_bpb"] = byte_score(m, old_sample)
            row = {"seed": seed, "mode": mode, "curve": curve, **result}
            rows.append(row)
            if seed == 201 and mode == "joint_replay":
                p = ROOT / "joint_replay.json"
                p.write_text(
                    json.dumps(
                        {k: v.tolist() for k, v in m.state_dict().items()},
                        separators=(",", ":"),
                    )
                )
                clone = AutoWriter(24)
                clone.load_state_dict(
                    {k: torch.tensor(v) for k, v in json.loads(p.read_text()).items()}
                )
                assert evaluate(clone, old_test, new_test) == {k: v for k, v in result.items() if k != "old_training_sample_bpb"}
            print(seed, mode, result, flush=True)
    (ROOT / "results.json").write_text(
        json.dumps(
            {
                "source": hashes,
                "new_source": new_hashes,
                "old_test": list(TEST),
                "old_train": TRAIN,
                "new_train": NEW_TRAIN,
                "new_test": NEW_TEST,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
