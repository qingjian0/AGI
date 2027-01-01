"""Byte-prediction comparison with real held repository sources."""
import hashlib
import json
import random
import sys
from array import array
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

from agi_ai.bounded_context import ContextCounts, ContextPredictor, HybridCounts, PartitionedCounts


class HashCounts:
    """Strong complete-count LRU rows; write recency, same interpolation."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.rows = OrderedDict()

    def probability(self, key, value, prior, alpha=2.):
        if key not in self.rows:
            return prior
        total, row = self.rows[key]
        return (row.get(value, 0) + alpha * prior) / (total + alpha)

    def write(self, key, value):
        if key not in self.rows:
            if len(self.rows) == self.capacity:
                self.rows.popitem(last=False)
            self.rows[key] = 0, {}
        total, row = self.rows[key]
        row[value] = row.get(value, 0) + 1
        self.rows[key] = total + 1, row
        self.rows.move_to_end(key)


class DenseBigram:
    """Direct indexed one-byte contexts with complete count vectors."""
    def __init__(self):
        self.counts = array("I", [0]) * 65536
        self.totals = array("I", [0]) * 256

    def probability(self, key, value, prior, alpha=2.):
        if not 256 <= key < 512:
            return prior
        row = key - 256
        return (self.counts[row*256+value] + alpha*prior)/(self.totals[row]+alpha)

    def write(self, key, value):
        if 256 <= key < 512:
            row = key - 256
            self.counts[row*256+value] += 1
            self.totals[row] += 1


def size(obj, seen):
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    n = sys.getsizeof(obj)
    if isinstance(obj, dict):
        return n + sum(size(k, seen) + size(v, seen) for k, v in obj.items())
    if isinstance(obj, (tuple, list)):
        return n + sum(size(v, seen) for v in obj)
    if hasattr(obj, "__dict__"):
        return n + size(vars(obj), seen)
    return n


def train(files, mode, cap):
    if mode == "packed":
        table = ContextCounts(cap//2, 2, 8)
    elif mode == "partitioned":
        table = PartitionedCounts(cap, 8)
    elif mode == "hybrid":
        table = HybridCounts(cap)
    elif mode == "hash":
        table = HashCounts(cap)
    else:
        table = DenseBigram()
    p = ContextPredictor(table)
    start = perf_counter()
    for data in files:
        p.process(data, score=False)
    elapsed = perf_counter()-start
    return p, elapsed


def row(seed, files, hold, mode, cap):
    # Each held document is tested frozen, then independently prequential.
    training = files.copy()
    random.Random(seed).shuffle(training)
    p, seconds = train(training, mode, cap)
    retained = size(p, set())
    frozen, online = {}, {}
    for name, data in hold.items():
        t = perf_counter()
        bpb = p.process(data, update=False)
        frozen[name] = [bpb, perf_counter()-t]
        adaptive, _ = train(training, mode, cap)
        t = perf_counter()
        bpb = adaptive.process(data, update=True)
        online[name] = [bpb, perf_counter()-t]
    result = {"seed": seed, "mode": mode, "capacity": cap,
              "train_bytes": sum(map(len, training)), "train_seconds": seconds,
              "retained_bytes_estimate": retained, "frozen": frozen, "online": online}
    if mode in ("packed", "partitioned", "hybrid"):
        result.update(payload_bytes=p.table.payload_bytes+p.unigram.itemsize*256,
                      evictions=p.table.evictions, decrements=p.table.decrements)
    return result


def main():
    root = Path(__file__).resolve().parents[2] / "src" / "agi_ai"
    train_names = ("state.py", "core.py", "adaptive_memory.py")
    held_names = ("capacity.py", "raw_numeric.py", "cognitive_state.py")
    files = [(root/name).read_bytes() for name in train_names]
    hold = {name:(root/name).read_bytes() for name in held_names}
    rows = []
    for seed in (13, 29, 47):
        for mode, caps in (("dense_bigram", [256]), ("packed", [128, 512, 2048]),
                           ("hash", [32, 128, 512, 2048]), ("partitioned", [128, 512, 2048]), ("hybrid", [1024])):
            for cap in caps:
                result = row(seed, files, hold, mode, cap)
                rows.append(result)
                print(json.dumps(result), flush=True)
    result = {"training_files": train_names,
              "held_files": {name:len(data) for name,data in hold.items()}, "rows": rows,
              "source_sha256": {name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                                for name in (*train_names, *held_names)}}
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
