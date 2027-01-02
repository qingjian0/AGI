# Blocked and recomputed exact prefix copying

The trained CopySequence previously materializes a full query-key score
and softmax array, with masked upper triangle. Here the same pointer is
computed in causal query blocks. Each block uses the entire available
prefix, not merely the most recent block; no truncation, answer access,
or new parameters. An optional non-reentrant activation checkpoint
recomputes only the pointer mixing block during backward, while both
query/key projections and recurrent base retain normal gradients.
API: `model(ids, mask, pointer_block_size=64, recompute_pointer=True)`.
Default unchanged; opt-in candidate only. In inference it simply blocks
without checkpointing. Training arithmetic remains quadratic in context;
only the temporary score shape is O(block_size * context) rather than
O(context^2). The base, output tensors and gradients also use storage.
Blocking alone retains saved activations across blocks.

## Actual CPU experiment

Inherited copy31 checkpoint, four source windows at positions 0,1024,2048,3072
in installed CPython textwrap.py, 256 and 1024 byte targets, three matched arms
each length, 4 AdamW updates per arm (24 completed updates, 61,440 byte targets).
No fresh model training or semantic benchmark; matched targets may have overlap
with historical code data. Each arm starts with identical checkpoint and
fresh optimizer, same source SHA256, four batch rows, 1 CPU thread.
Executed each arm in a separate fresh process, ordered dense/blocked/recompute.
Times are median of updates 2–4, not alternating or independent multi-run
benchmark; other workers were active. Peak process RSS includes interpreter,
PyTorch, optimizer, etc., not GPU or exact tensor allocator peaks.
Saved-tensor hook counts logical bytes packed during forward (can count aliases
repeatedly, excludes backward recomputation workspace). These are explicitly
different memory metrics.

| Context | mode | median step seconds | forward saved logical bytes | peak RSS KiB |
|---:|---|---:|---:|---:|
|256|dense|0.10448|19073552|356388|
|256|blocked|0.09816|18059792|354816|
|256|recompute|0.10420|11866640|352528|
|1024|dense|0.62695|114688016|506488|
|1024|blocked|0.46273|94412816|452312|
|1024|recompute|0.55971|50569232|432304|

At 1024, recompute saved-hook logical bytes decreased 55.91%;
process peak RSS decreased 14.65%. Blocked-only step time 1.35x faster,
recompute 1.12x, limited to these observed runs. At 256 there is little
process RSS change. Both blocked modes exactly match initial FP32 logits and
argmax for every training position; max gradient difference 5.96e-8,
max parameter difference after 4 updates 2.98e-8; all recorded losses
identical. Double precision masked holes/all-empty row gradient parity tests
also pass to 1e-10. This does not guarantee bitwise equivalent GPU/AMP, speed at
larger lengths, or improved language capability. No new weights promoted
because engineering outputs are numerically equivalent; raw temporary tensor
comparison files are reproducible, not included in publication.

Reproduce (free CPU): `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.sequence_optimization.run`.
Test: `PYTHONPATH=src pytest tests/test_blocked_pointer.py`. Three tests passed
and Ruff clean.
