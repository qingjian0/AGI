"""Paired Core training with source-disjoint CPython modules."""

import hashlib
import json
import math
import platform
import sysconfig
from pathlib import Path

import torch

from agi_ai.auto_writer import AutoWriter
from agi_ai.core import Core, graph, rules
from experiments.partitioned_core.run import loss

ROOT = Path(__file__).parent
TRAIN = ["ast", "argparse", "pathlib", "textwrap", "calendar", "statistics", "difflib", "configparser"]
TEST = ["csv", "ipaddress", "pprint"]


def corpus():
    root = Path(sysconfig.get_path("stdlib"))
    docs = {k: (root / (k + ".py")).read_bytes() for k in TRAIN + TEST}
    seen = {docs[k][i : i + 10] for k in TRAIN for i in range(len(docs[k]) - 10)}
    train = torch.cat(
        [
            torch.frombuffer(bytearray(docs[k]), dtype=torch.uint8).unfold(0, 11, 1)
            for k in TRAIN
        ]
    )
    held = {}
    for k in TEST:
        raw = docs[k]
        indices = [i for i in range(len(raw) - 10) if raw[i : i + 10] not in seen]
        held[k] = torch.tensor([list(raw[i : i + 11]) for i in indices])
    return train, held, {k: hashlib.sha256(v).hexdigest() for k, v in docs.items()}


@torch.no_grad()
def score(m, held, seed):
    torch.manual_seed(seed + 80000)
    bpb = {
        k: sum(float(loss(m, 0, w)) * len(w) for w in data.split(512))
        / len(data)
        / math.log(2)
        for k, data in held.items()
    }
    pairs, q, y = rules(1024)
    rule = int((m.infer(pairs, q).argmax(1) == y).sum())
    hits = {}
    for d in (3, 6, 12):
        edges, nodes, kind = graph(512, d)
        state = m.encode(edges)
        x = nodes[:, 0]
        ok = torch.ones_like(x, dtype=torch.bool)
        for i in range(d + 1):
            z, h = m.edge(state, x, kind)
            ok &= (h > 0) == (i == d)
            if i < d:
                x = z.argmax(1)
        hits[str(d)] = int((ok & (x == nodes[:, -1])).sum())
    return {"bpb": bpb, "rule": rule, "graph": hits}


def main():
    torch.set_num_threads(1)
    train, held, hashes = corpus()
    rows = []
    for seed in (101, 102, 103):
        for cls in (Core, AutoWriter):
            for joint in (False, True):
                torch.manual_seed(seed)
                m = cls(24)
                opt = torch.optim.Adam(m.parameters(), lr=0.01)
                torch.manual_seed(3000 + seed)
                curve = []
                for step in range(200):
                    w = train[torch.randint(len(train), (64,))].long()
                    edges, nodes, k = graph(64, 3)
                    pos = torch.randint(4, (64,))
                    b = torch.arange(64)
                    g = (
                        edges,
                        nodes[b, pos],
                        k,
                        nodes[b, (pos + 1).clamp_max(3)],
                        (pos == 3).float(),
                    )
                    r = rules(64)
                    code = loss(m, 0, w)
                    objective = code + loss(m, 1, g) + loss(m, 2, r) if joint else code
                    opt.zero_grad()
                    objective.backward()
                    opt.step()
                    if (step + 1) % 20 == 0:
                        curve.append(float(code.detach()) / math.log(2))
                scores = score(m, held, seed)
                if seed == 101 and joint:
                    path = ROOT / (cls.__name__ + ".json")
                    path.write_text(
                        json.dumps(
                            {k: v.tolist() for k, v in m.state_dict().items()},
                            separators=(",", ":"),
                        )
                    )
                    copy = cls(24)
                    copy.load_state_dict(
                        {
                            k: torch.tensor(v)
                            for k, v in json.loads(path.read_text()).items()
                        }
                    )
                    assert score(copy, held, seed) == scores
                row = {
                    "seed": seed,
                    "model": cls.__name__,
                    "joint": joint,
                    "curve": curve,
                    **scores,
                }
                print(row, flush=True)
                rows.append(row)
    result = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "source": hashes,
        "train_windows": len(train),
        "held": {k: len(v) for k, v in held.items()},
        "rows": rows,
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
