# Compiled soft latest-write attention

Existing pair_memory.read_pairs(..., latest_only=True) masks every
overwritten key on every query. The optional LatestPairs index compiles the
last write of each discrete key once. For small alphabets it uses indexed
max-position reduction; for sparse alphabets stable sorting avoids a dense
key universe allocation. The compiled index is padded to the largest active
key count in a batch. Its reads recompute embedding vectors from current
parameters and remain differentiable in both embedding and query.

For L writes, U distinct keys (U <= L), D-dimensional embeddings, and Q
queries, direct soft attention scans L keys per query; the compiled
attention scans U. Compilation is O(L + vocabulary) for the dense method,
O(L log L) for sorted sparse method, and has temporary storage cost. This
does not alter the semantics of latest_only: the last write must be correct.
It is not semantic compression or a learned overwrite policy.

Three seeds, single CPU thread, batch 4, width 24, vocabulary 256;
median of 3 warmed runs each. Compared to the old query loop and to a
stronger vectorized all-queries baseline with a single latest mask.
Reported complete cost includes building the new index; retained tensor
payload is compared with original retained pairs, not peak process RAM.

| Length | Queries | Speedup vs original loop | vs vectorized | Payload reduction |
|---:|---:|---:|---:|---:|
| 256 | 1 | 0.55x | 0.40x | 1.44x |
| 4096 | 64 | 134.91x | 14.43x | 15.06x |
| 32768 | 1 | 7.45x | 2.01x | 120.47x |
| 32768 | 64 | 399.29x | 73.44x | 120.47x |

These are ratios of per-seed timing medians (median across seeds), not
end-to-end model throughput. A previous development run had 329x/57.2x
in the final row, demonstrating timing noise; use the exact saved raw
final run rather than claiming a robust universal 399x. No paid compute,
no training updates. All 18 paired conditions matched to FP32 max absolute
error 1.431e-6 and FP64 regression matched embedding/query gradients.
Four unit tests cover ragged active groups, last-write semantics, sparse
alphabet, invalid domains and invalid temperature. Missing query keys
still produce a soft guess, not a valid certified lookup. No default
promotion until actual model integration and changing-memory workloads
are assessed.

Reproduce:
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.compiled_pair_attention.run
PYTHONPATH=src python -m pytest tests/test_compiled_pair_attention.py
```
