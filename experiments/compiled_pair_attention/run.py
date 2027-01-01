"""Matched soft latest-attention benchmark, including compilation cost."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from agi_ai.compiled_pair_attention import LatestPairs
from agi_ai.pair_memory import read_pairs


def timed(fn, repeats=3):
    fn()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        value = fn()
        elapsed.append(perf_counter() - start)
    return value, median(elapsed)


def vectorized(embedding, pairs, q):
    # Strong direct reference: prepare the original latest mask once, batch
    # all independent queries, and scan original retained pairs.
    keys, values = pairs.unbind(-1)
    positions = torch.arange(keys.size(1)).expand_as(keys)
    last = keys.new_full((len(keys), len(embedding)), -1)
    last.scatter_reduce_(1, keys, positions, reduce="amax", include_self=True)
    valid = positions == last.gather(1, keys)
    scores = q.bmm(F.embedding(keys, embedding).transpose(1, 2)) * 24
    weights = scores.masked_fill(~valid[:, None], float("-inf")).softmax(-1)
    return weights.new_zeros(len(keys), q.size(1), len(embedding)).scatter_add(
        2, values[:, None].expand_as(weights), weights)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    rows = []
    for seed in (13, 29, 47):
        gen = torch.Generator().manual_seed(seed)
        e = F.normalize(torch.randn(256, 24, generator=gen), dim=-1)
        for length in (256, 4096, 32768):
            pairs = torch.randint(256, (4, length, 2), generator=gen)
            for count in (1, 64):
                q = F.normalize(torch.randn(4, count, 24, generator=gen), dim=-1)
                index, build = timed(lambda pairs=pairs: LatestPairs.compile(pairs, 256, 256))
                direct, original = timed(lambda e=e, pairs=pairs, q=q: torch.stack([
                    read_pairs(e, pairs, x, 256, latest_only=True) for x in q.unbind(1)], 1))
                strong, vector = timed(lambda e=e, pairs=pairs, q=q: vectorized(e, pairs, q))
                actual, read = timed(lambda index=index, e=e, q=q: index.read(e, q))
                error = float((direct - actual).abs().max())
                assert error < 2e-6 and torch.allclose(strong, actual, atol=2e-6, rtol=2e-6)
                row = {"seed": seed, "length": length, "queries": count,
                       "build_seconds": build, "reference_seconds": original,
                       "vectorized_seconds": vector, "read_seconds": read,
                       "total_seconds": build + read, "max_abs_error": error,
                       "original_payload_bytes": pairs.numel() * pairs.element_size(),
                       "compiled_payload_bytes": index.payload_bytes}
                rows.append(row)
                print(json.dumps(row), flush=True)
    Path(__file__).with_name("results.json").write_text(json.dumps({
        "torch": torch.__version__, "threads": 1, "batch": 4, "width": 24,
        "rows": rows, "timing": "median of 3 warmed CPU repetitions"
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
