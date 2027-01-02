# Exact query/key-tiled pointer over ragged streaming history

Existing grouped `CopySequence.advance` right-aligns old histories and
batches equal observed current lengths, but still materializes the entire
quadratic query-by-history score tensor. The existing blocked pointer
optimization only supports the whole-prefix forward interface. We extend
the streaming interface (opt-in; no default architecture/weight changes):

```python
logp, state = model.advance(
    ids, state, mask, grouped=True, pointer_block_size=64,
    recompute_pointer=True, key_tile_size=128)
```

Without `key_tile_size`, query blocks preserve all accessible keys and
checkpoint only the pointer mixture. With key tiling, the byte vocabulary
distribution is computed using an online partition function and weighted
numerator, not truncated or independently normalized tiles. For a query,
old state $m,Z,N$ and tile scores $s_j$ update as

$$
m' = \max(m,\max_{j\in\text{valid tile}}s_j),\quad
Z'=e^{m-m'}Z+\sum_j e^{s_j-m'},\quad
N'=e^{m-m'}N+\sum_j e^{s_j-m'}\operatorname{onehot}(id_j).
$$

The pointer is $N/Z$; no key can contribute before its observed time.
Leading ragged padding and entirely inaccessible tiles contribute zero.
The common shift is detached in automatic differentiation, which preserves
the normalized numerator/denominator gradient mathematically. FP16/BF16
accumulate numerator and denominator in FP32, avoiding overflow of a long
uniform partition sum. Maximum forward score tile shape is (B Q K)
(query block Q, key tile K), plus byte numerator (B Q 256), instead of
(B Q H) for total history H. This is a temporary activation bound, not
a bound on saved backward tensors: history storage remains linear,
recomputation has extra work, padding is still present, and total pointer
arithmetic remains quadratic in full sequence length.

## Actual matched optimization

8 fresh-process CPU arms (2 lengths x 4 modes), 3 actual AdamW updates
per arm, same inherited width31 copy31 weights, AdamW lr1e-4, same 6-row
raw contiguous CPython `dataclasses.py` bytes scattered into ragged masks,
3 current chunks. Total **24 actual optimization updates and 129,780
observed next-byte target exposures**. Separate process per arm, PyTorch
2.16.0+cpu, one thread, concurrent other research jobs. Logical saved
tensor byte counts come from forward saved-tensor hooks; process RSS
includes interpreter and allocations, not tensor memory specifically and
not GPU VRAM. Time is median of the last two steps, noisy, not a universal
speed estimate. Full whole-prefix recompute is a strong baseline when the
entire sequence is available, not in a streaming-only memory contract.

| context | mode | seconds | saved logical bytes | peak process RSS KiB |
|---:|---|---:|---:|---:|
|768|grouped dense|0.628545|82,955,285|443,352|
|768|query remat|0.736763|45,438,628|417,004|
|768|query+key tiled remat|0.687920|45,438,628|419,312|
|768|whole recompute|0.430804|50,104,984|414,684|
|1536|grouped dense|1.308164|215,656,604|628,720|
|1536|query remat|1.584059|96,622,056|518,548|
|1536|query+key tiled remat|1.538940|96,622,056|519,132|
|1536|whole recompute|1.045984|107,469,856|538,176|

At 1536, query remat decreases saved logical bytes **55.20%** and process
RSS **17.52%**, but is slower; whole recompute is fastest here. All losses
identical, all argmax equal; query-remat initial logits bitwise equal,
tiled maximum logit difference 1.90735e-6, gradient difference 4.47035e-8,
final parameter difference 1.78814e-7. No model promotion or inference
capability change. Temporary NPZ arrays for comparison are not fitted
model deliverables; model checkpoint defaults unchanged.

## Held ragged previous history admission (no gradients)

Construct legitimate prior states using actual raw `inspect.py` prefixes
of 12,288 / 8,192 / 0 / 4,096 bytes. Earlier pointer outputs are unnecessary
for these known observed prefixes, so prefill recurrent state and exact
pointer keys in 256-byte chunks. Admit 512 actual newly observed bytes per
row, same fixed previous state in 3 repeats per arm. No true answers,
generated tokens or prefilled future information. This tests observation
admission and next-byte output, not free generation throughput. 18,432
actual current byte evaluations across arms, no optimizer updates.

| mode | median admission sec | prefix peak RSS KiB | total peak RSS KiB |
|---|---:|---:|---:|
|grouped dense|0.470783|247,976|644,968|
|query blocked|0.902026|247,952|334,372|
|query+key tiled|1.273181|247,828|282,176|

Query blocking reduces total RSS 48.16%; query+key tiling **56.25%** and
the extra process high-water after prefill from 396,992 to 34,348 KiB
(-91.35%), at longer observed wall time. Blocked outputs bitwise equal,
tiled max 3.09944e-6 and all argmax equal. Strong existing grouped dense
baseline remains fastest. These memory reductions hold for the measured
specific CPU workloads, not all workloads or hardware.

## Verification and commands

8 new regression tests (15 combined with previous grouped and blocked
pointer tests), FP64 output/state/full-gradient parity including previous
state and historical keys, arbitrary holes, empty chunk, malformed option
rejection, large logits, and >65,504-key FP16 denominator overflow guard.
Ruff clean. Existing default path remains unchanged. Full raw per-arm
numbers, source and weight hashes, and commands saved in
`results.json`, `long_history.json`, `run.log`, `long_history.log`.

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.unified_stream_correctness.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.unified_stream_correctness.long_history
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest tests/test_streaming_pointer_tiles.py tests/test_grouped_copy_stream.py tests/test_blocked_pointer.py
ruff check src/agi_ai/copy_stream.py src/agi_ai/adaptive_cognition_training.py src/agi_ai/tiled_pointer.py tests/test_streaming_pointer_tiles.py experiments/unified_stream_correctness
```
