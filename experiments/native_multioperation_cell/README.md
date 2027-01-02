# One learned decimal kernel, distinct learned operation coordinates

This is a native multi-operation arithmetic component, not a general language
model or an autonomous parser. Both operation glyphs, ordered operands, format,
and decimal digits are supplied via a deliberately restricted parser. No
external pretrained weights and no GPU. There is one **4,000-parameter**
transition tensor and **220** trainable route parameters, rather than a separate
arithmetic kernel per operation.

## Mechanism

Let $K_{a,d,s,o,s'}$ denote a stochastic next digit/state kernel. For parsed
operation glyph $g$, a learned coordinate map $C_g(b,d)$ transports the
right input digit, and learned initial state, sign and overflow charts decode
the output. At each digit:

$$
P(o,s')=\sum_{s,d}b(s)C_g(b_{digit},d)K_{a,d,s,o,s'}.
$$

Two operand directions reuse exactly the same weights. Sign prediction chooses
the emitted magnitude direction; the overflow chart emits one extra digit.
The cell receives final signed integer answers only, re-encoded as two
low-order digits, sign and leading digit for the two-digit training domain;
no intermediate carry/borrow traces. Parser uses last assignment, operator
glyph and operand order; canonical formatting trims zeros and adds newline.
The known mathematical identity/complement and terminal state orientation
are **initialization priors** in anchored runs, not claims of invented
arithmetic. The kernel starts random in all from-scratch runs.

## Main controlled experiment

3 data/initialization seeds × 3 arms × 800 AdamW updates, 128 answer pairs
per update. 7,200 actual updates, 921,600 raw pair exposures (two directions
computed internally). Equal 4,220 parameters, identical data hashes per seed.
Recurrence reset arm has the same anchored initialization but resets belief
at each digit; random arm learns all parameters without anchor. Source data
two-digit only (0–99); a deterministic hash of unordered operand pairs
excludes every test pair from this range. Train uses no held prompts.

Test 384 independent four-way causal quadruples, 1,536 unique prompts.
Each quad all four input byte multisets equal; causal swap changes used
left value and unused spare, independent nuisance swap changes two other
unused values. Each answer has a novel output digit not in the input.
2/4/16/64-digit, addition and subtraction, 48 quads per panel.
Actual output is generated from prompt only (fixed maximum 80 bytes),
no answer prefix, answer length or operation result supplied. Also 348
stress cases/model (zeros, carries, borrow, sign, mixed widths), and 12
worlds per depth with mixed operations and model-output feedback. Only
currently valid nonnegative trajectories supported by external controller.
Exact arithmetic/parser oracle resolves all input records.

| Arm (3 seeds pooled) | Free exact /4608 | Strict /1152 | 64-digit exact /1152 | Stress /1044 | 64-step complete /36 |
|---|---:|---:|---:|---:|---:|
| Anchored recurrence |4608|1152|1152|1044|36|
| Anchored reset |802|119|0|219|0|
| Random recurrence |2354|516|272|405|0|

Anchored seeds all independently achieve 1,536/1,536, strict384/384.
Every kernel learns all 200 hard digit/carry transitions exactly as addition
post hoc. Swapping only the four learned glyph charts at inference
(coordinates, initial, sign, leading) yields the opposite operator
1,536/1,536 in all three seeds **without modifying the kernel**.

## Matched chart reacquisition

Take the trained frozen kernel and reset **both** glyph maps, initial state,
sign and overflow charts to random. Compare to a random frozen kernel;
all 220 chart params learn, 4,000 kernel params never change. 3 seeds × 2
arms × 300 AdamW updates using new data streams, 1,800 updates and 230,400
answer-pair exposures. Old shared kernel was exposed to **both** operations,
so this experiment demonstrates coordinate reacquisition, not held-operation
transfer.

| Frozen source (same 220 trainable parameters) | Free exact /4608 | Strict /1152 | 64-digit /1152 | Stress /1044 | 64-step /36 |
|---|---:|---:|---:|---:|---:|
| Random kernel |2|0|0|3|0|
| Learned kernel |4608|1152|1152|1044|36|

All three random-initialized routes learn the exact identity/9-complement
maps and initial-state assignments without hard coding those maps during
adaptation. All fifteen saved train/test weights are hash-bound and replay
every raw output, metrics and chain final states exactly. This is evidence
for a reusable arithmetic coordinate mechanism within a given decimal family.
It does not show discovery of arbitrary operators, no autonomous variable
binding or natural semantic understanding; strong exact parser already has
perfect accuracy and fewer resources.

## Sequential acquisition of an unseen operation

Independent source kernels start random, train for 600 updates per seed
on addition **only**, no subtraction samples or labels. Identity coordinate
initialization is supplied for source addition. Unused minus chart is reset
to random and evaluated before seeing any minus labels. New subtraction-only
training uses disjoint RNG streams and 300 updates per seed, comparing the
frozen learned addition kernel to an equal-size frozen random kernel.
The old addition-chart values are restored every update (avoid optimizer
weight-decay drift); after adaptation, the source kernel and all old-chart
entries are bitwise unchanged in learned-kernel arm. Only 110 effective
new-chart parameters (a slice of operation-conditioned parameters) adapt.
Although optimizer tensors have 220 elements, the other 110 entries are
restored and never altered at inference. Both kernels and new charts have
the same capacity and exposures. The random-kernel control changes the
source kernel, so its old addition score is **not a retention comparison**.

| Stage (3 seeds pooled) | Addition exact /2304 | Addition strict /576 | Subtraction exact /2304 | Subtraction strict /576 | 64-digit subtraction /576 | Mixed 64-step /36 |
|---|---:|---:|---:|---:|---:|---:|
| Addition only, random minus chart |2304|576|6|0|0|0|
| New minus, frozen random kernel |0|0|10|0|0|0|
| New minus, frozen learned addition kernel |2304|576|2304|576|576|36|

Each of the three source additions was already exact on its complete
held panel. New subtraction maps learn all ten complement coordinates and
correct initial state from final labels; old addition retains exact
predictions and identical frozen parameters. This is transfer to a held
operation family given a new glyph and compatible coordinate architecture,
not learning how to infer operation roles from arbitrary natural-language
prompts. No raw-source semantic or unified AGI promotion. Source kernel is
provenance-limited to addition under known digit recurrence, with explicit
old chart and terminal orientation priors.

Total 12,600 actual AdamW updates, 1,612,800 raw pair exposures, 24 NPZ
checkpoints (7,200 main + 1,800 reacquisition + 3,600 sequential acquisition).
All sources, logs, actual outputs, result ledgers and replay are provided
for verification; no paid compute. All eval arms share 1,536 unique strict
held prompts, so counts pooled over seeds are repeated model evaluations,
not independent input samples. The stress panel contains simple cases
(and not necessarily disjoint operands for longer-width groups); main
two-digit strict test explicitly excludes all its unordered operand pairs
from all stages' training. Long-width noncopy panels use only full-width
operands outside the training range. Reproducibility:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.native_multioperation_cell.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.native_multioperation_cell.transfer
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.native_multioperation_cell.novel_operator
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.native_multioperation_cell.verify
PYTHONPATH=src:. python -m pytest tests/test_native_multioperation.py
```
