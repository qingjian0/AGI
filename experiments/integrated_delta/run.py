"""Actual Adam-step comparison of opt-in block delta and serial Core."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.block_delta import BlockDeltaCore
from agi_ai.core import Core, graph, rules

PANELS = ((32, 3), (256, 12), (1024, 48))


def records(seed, length, depth, count, batch, filename):
    torch.manual_seed(seed)
    raw = torch.tensor(list(Path("src/agi_ai", filename).read_bytes()))
    windows = raw.unfold(0, length+1, 1)
    out = []
    for _ in range(count):
        w = windows[torch.randint(len(windows), (batch,))]
        edges, nodes, kind = graph(batch, depth)
        pos = torch.randint(depth+1, (batch,))
        b = torch.arange(batch)
        out.append((w, (edges, nodes[b, pos], kind,
                    nodes[b, (pos+1).clamp_max(depth)], (pos == depth).float()), rules(batch)))
    return out


def losses(model, record):
    w, (edges, node, kind, y, end), (pairs, q, label) = record
    byte = model.language(w[:, :-1])
    z, h = model.edge(model.encode(edges), node, kind)
    r = model.infer(pairs, q)
    l_byte = F.cross_entropy(byte, w[:, -1])
    l_edge = F.cross_entropy(z, y) + F.binary_cross_entropy_with_logits(h, end)
    l_rule = F.cross_entropy(r, label)
    return (l_byte, l_edge, l_rule), (byte, z, h, r)


def train_step(model, opt, record):
    opt.zero_grad(set_to_none=True)
    l, _ = losses(model, record)
    sum(l).backward()
    opt.step()
    return float(sum(l).detach())


@torch.no_grad()
def evaluate(model, data):
    ce = 0.
    correct = torch.zeros(4)
    count = 0
    for record in data:
        (w, (_, _, _, y, end), (_, _, label)) = record
        l, (byte, z, h, r) = losses(model, record)
        n = len(w)
        ce += float(l[0]) * n
        for i, p in enumerate(((byte.argmax(1) == w[:, -1]), (z.argmax(1) == y),
                                ((h > 0) == end.bool()), (r.argmax(1) == label))):
            correct[i] += p.sum()
        count += n
    return {"bpb": ce / (count * math.log(2)), "counts": correct.int().tolist(), "n":count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    weights = {}
    paths = ("src/agi_ai/state.py", "src/agi_ai/capacity.py", "src/agi_ai/core.py",
             "src/agi_ai/block_delta.py")
    for seed in (13,29,47):
        for length, depth in PANELS:
            data = records(seed+10000, length, depth, args.steps, args.batch, "state.py")
            held = records(seed+20000, length, depth, 8, args.batch, "capacity.py")
            torch.manual_seed(seed)
            serial = Core(24)
            block = BlockDeltaCore(24, 32)
            block.load_state_dict(serial.state_dict())
            opts = [torch.optim.Adam(m.parameters(), lr=.003) for m in (serial, block)]
            times = [[], []]
            traces = [[], []]
            for i, rec in enumerate(data):
                # Alternate order to reduce systematic timing bias; include zeroing, loss,
                # backward, Adam update. Data generation and held evaluation excluded.
                for j in ((0,1) if i%2 == 0 else (1,0)):
                    m, opt = (serial,block)[j], opts[j]
                    start = perf_counter()
                    value = train_step(m, opt, rec)
                    times[j].append(perf_counter()-start)
                    traces[j].append(value)
            error = max(float((a-b).detach().abs().max())
                        for a,b in zip(serial.parameters(),block.parameters(),strict=True))
            s, b = (evaluate(m, held) for m in (serial,block))
            row = {"seed":seed,"context":length,"chain_depth":depth,"updates_per_arm":args.steps,
                   "parameters":sum(p.numel() for p in serial.parameters()),"memory_bytes_per_item":24*24*4,
                   "serial_seconds":sum(times[0]),"block_seconds":sum(times[1]),
                   "speedup":sum(times[0])/sum(times[1]),"serial_step_median":median(times[0]),
                   "block_step_median":median(times[1]),"serial_held":s,"block_held":b,
                   "max_parameter_diff":error,
                   "max_loss_diff":max(abs(x-y) for x,y in zip(*traces, strict=True)),
                   "serial_losses":traces[0],"block_losses":traces[1],"serial_step_seconds":times[0],
                   "block_step_seconds":times[1]}
            rows.append(row)
            print(json.dumps(row),flush=True)
            if seed==13 and length==1024:
                for key,m in (("serial",serial),("block",block)):
                    for name,v in m.state_dict().items():
                        weights[f"{key}.{name}"]=v.detach().numpy()
    out = Path(__file__).parent
    np.savez_compressed(out/"weights_seed13.npz", **weights)
    (out/"results.json").write_text(json.dumps({"config":vars(args), "torch":torch.__version__,
        "rows":rows,"source_sha256":{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}},
        indent=2)+"\n")


if __name__ == "__main__":
    main()
