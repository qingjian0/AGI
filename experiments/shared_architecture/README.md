# Shared relational prefix baseline (CPU)

The question is whether a stronger uncompressed causal association mechanism
can resolve failures of the small shared byte sequence model. This candidate
adopts established multihead causal attention on GRU states, with a featurewise
learned gate between contextual and local representations. It is not an
original attention algorithm. No task identifier, parser or answer-generating
routine is used in model inference.

`r_i = sum_{j<=i} softmax_j(q_i k_j / sqrt(d_head)) v_j`.

Three seeds (241, 251, 257), each architecture 100 fresh AdamW updates. All
three arms receive identical raw bytes and answer targets per seed, including
102,400 code target bytes and 800 generated labels per task per seed. These
are sampled positions, not unique bytes. Parameters, optimizer, number of
updates and information access are matched; wall time and complexity differ.
The source manifest records CPython file hashes.

| Mean or pooled held metric | GRU | delta | relational |
|---|---:|---:|---:|
| Parameters | 29,376 | 29,409 | 29,376 |
| Code BPB (seed mean) | 4.05628 | 4.01747 | 4.02877 |
| Generated Boolean exact / 144 | 67 | 67 | 63 |
| Synthetic recall exact / 144 | 39 | 34 | 38 |
| Synthetic correction exact / 144 | 34 | 32 | 32 |
| Independent real CPython free exact / 72 | 0 | 0 | 0 |
| Independent counterfactual paired rank / 36 | 0 | 1 | 1 |
| Mean training seconds (shared CPU) | 10.12 | 6.74 | 7.40 |

The independent evaluator holds functions calendar.weekday, string.capwords,
textwrap.shorten out of the generated training call families. Its prompts
include source and call; each counterfactual pair preserves the byte
multiset but changes the true return. Complete outputs are generated
without teacher answers. Code corpus module source-separation does not
prove absence of semantic overlap with this evaluator.

The optional one-seed capacity stress keeps the same saved weights and
uses fresh synthetic histories with 4, 8 and 16 keys (training has 3 keys).
At 16 keys, recall is 31/192, 25/192, 30/192 and correction 46/192,
40/192, 43/192 respectively. The trivial exact-key oracle remains 192/192.
No stable learning or capacity superiority appears. Even uncompressed
prefix access does not by itself deliver semantic understanding.

A hypothetical incremental prefix KV cache costs 2*T*d values instead of
a fixed-width recurrent state or fixed-size d-by-d delta state. This
experiment actually recomputes prefixes, and does not measure incremental
inference throughput or true peak memory. The architecture is not promoted.

Reproduce (from repository root, compatible PyTorch and NumPy installed):

```
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.shared_architecture.run --steps 100 --seeds 241 251 257
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.shared_architecture.capacity
PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest tests/test_shared_architecture.py
```

Three unit tests passed: exact FP64 explicit pairwise forward and all
parameter/input gradients, causal-prefix/hole-mask invariance, finite
gradients and parameter-budget check. All first-seed checkpoints reload
and reproduce held metrics. No paid compute.

The relational candidate does not implement incremental state cache; calling
the inherited stream interface now raises an explicit NotImplementedError.
All reported scores use full causal forward passes.
