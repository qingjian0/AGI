# Shared Core with compiled latest-pair memory

The prior benchmark optimized isolated soft latest-write reads. This study
replaces the delta state with a common compiled latest-pair state for all
three existing Core task heads. Byte decoding still has its original
three-byte decoder; rule inference reads the eight provided key IDs; graph
inputs and typed query IDs remain supplied. All arms store 28,970 parameters,
but the deterministic index does not use the original learned write gate.
External state capacity and compute differ, so this is a mechanism comparison,
not equal active-memory or FLOP comparison. The default Core remains unchanged.

Three seeds (13,29,47), 100 Adam updates per arm, batch32 per task, same
training records, randomly initialized matched seeds. 900 formal updates
across original delta, soft indexed with log-score stop, and soft indexed
with centered self-probability stop. The last arm was added after diagnosing
stop-head failures in a development run. It takes self-loop semantics as
given. It does not infer the termination rule from arbitrary raw sequences.
All saved seed13 checkpoints reload with identical evaluation dictionaries.

| Metric (3 seed aggregate) | Delta | Indexed log-stop | Indexed mass-stop |
|---|---:|---:|---:|
| Held code BPB | 3.7090 | 4.5644 | 4.5644 |
| Second code file 128-byte BPB | 5.7535 | 6.1494 | 6.1493 |
| 12-hop exact endpoint + stop /1536 | 18 | 512 | 1536 |
| Given 96-hop endpoint /384 | 10 | 384 | 384 |
| Median elapsed CPU full joint training s | .8941 | .4423 | .4326 |
| State bytes at depth96, per episode | 2304 | 3298 | 3298 |

The indexed arm is about 2.07x faster in this small full optimization loop,
not 1000x. It improves the fully observed typed-graph task, but code
prediction substantially regresses and the state can grow. Exact direct
latest-key lookup already solves these fully observed graph tasks without
training (prior long_chain and scaling_memory baselines). No promotion.

## Identical inference on an actual 527,969-byte source stream

Load the **same** trained indexed_mass checkpoint into compiled and raw
latest-only models. Concatenate 141 tracked public source files from
852e2a9, excluding the actual training file state.py. Same-repository code
may share style or material. The source hash and per-length raw timing
are in long_stream.json; one CPU thread, median of 3 warmed full language
calls, including compilation and final decoder, not token generation or
full pretraining. No additional parameter updates.

| Input bytes | Full language speedup | Logical retained pair payload ratio | Actual source tensor backing/index ratio |
|---:|---:|---:|---:|
| 8192 | 3.36x | 104.18x | 52.10x |
| 65536 | 7.77x | 693.03x | 346.52x |
| 527969 | 19.66x | 5176.16x | 2588.08x |

At 527969 bytes, the index retained 1632 B vs 8447488 B logical pair
payload (4223752 B backing long input tensor); logits exactly matched
the raw latest-only read. The final next-byte prediction was wrong.
The index discards overwritten keys by construction; the ratio is
not process peak RAM, real semantic retention, or proof of arbitrary
long-context understanding. The input tensor still exists during this
measurement. Exact forward/gradient parity tests compare compiled and
raw latest paths; delta and latest paths do not have identical semantics.

Reproduce with training dependencies installed:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.indexed_core.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.indexed_core.long_stream
PYTHONPATH=src python -m pytest tests/test_indexed_core.py
```
