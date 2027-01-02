# Ordered context span reconstruction, shared causal byte model

Question: can a source reconstruction objective requiring context beyond a missing
span improve shared byte representations, with benefits to ordinary causal code
prediction, actual free outcomes and retention? This is a matched auxiliary
training objective experiment, not a larger-capacity model. The inherited
29,442-parameter 809_constant Native Cognition checkpoint is the common start
(no external pretrained model). Two fresh data seeds, each three arms of 80
AdamW updates on CPU. All arms have identical source examples, target-byte counts,
model shape, optimizer, causal code NLL, actual gcd/lcm answer supervision and
old-task losses. Training source modules and their SHA256 are in the results.
Old numeric functions unrelated to gcd/lcm are not newly acquired in this study.

For each 128-byte source window select a 12-byte span starting uniformly at
offset 24–64. Three auxiliary arms reorder identical bytes and use the same
label span:

- causal control: prefix, delimiter 0, span, suffix, delimiter 1. At prediction
  time the suffix lies strictly after the span.
- shuffle: prefix, delimiter 0, shuffled suffix, delimiter 1, span.
- ordered: same serialization as shuffle, with intact suffix order.

The delimiter bytes are supplied task structure. All reconstruction is strictly
causal in serialized input (no bidirectional attention or use of future target
bytes). Teacher forcing sees previous target bytes during training only. The
suffix is visible in the reconstruction task, not in ordinary continuation
or API answer generation. Causal control compares access to right context,
shuffle controls the suffix's raw byte multiset. Their transformed context and
target position are deliberately different; source exposure and number of loss
positions are matched, not information. The span location/count is explicit.
The shared byte decoder has no new task-specific head.

Tests use 32 real CPython textwrap held windows screened against training-source
32-grams, with separate source manifest. Auxiliary scores include teacher-forced
BPB, byte accuracy and exact span; a frozen fixed-width 12-step inference audit
(free_spans.py) supplies no true target prefix and no target bytes, with noncopy
aligned counts. This fixed-width task is distinct from free answer generation,
which uses fixed cap 14 and newline termination. Held same/long/changed-format
CPython gcd/lcm groups consist of equal-multiset changed-answer calls, swapped
operands, and all answers require digits absent from their prompts. Training
calls are disjoint from these held prompts. These APIs are not unseen operation
families. Retention metrics are existing constrained tasks, not proof of general
retention. Evaluation is limited to one independent code module and these small
panels; no claim of language understanding or AGI.

Train-source exact substring lookup comparator searches prefix lengths
16/8/4/2/1, with or without right-side suffix, then chooses the most common
12-byte completion. On 32 held spans, causal lookup 81/384 aligned bytes,
0/32 exact, ordered 106/384 and 1/32. This baseline uses an explicit search of
source docs and supplied structure. It is not a learned model.

Reproduce with OMP_NUM_THREADS=1 PYTHONPATH=src:. python -m
experiments.joint_real_context.run; repeat for .baseline and .free_spans.
Tests: pytest tests/test_joint_real_context.py.

## Actual results

480 optimizer updates, 3,840 span targets per arm, 40,960 causal code
targets per arm, 2,746 (seed 1301) or 2,828 (1303) new answer-byte targets
per arm, and 160 each old semantic, memory and correction targets. The
source-exposure SHA matches within both seeds. Six NPZ files verified.
Warm independent code BPB 3.51338.

| Mode | Seed1301 code BPB | Seed1303 code BPB | Ordered span teacher BPB 1301 /1303 | Ordered free aligned bytes /768 |
|---|---:|---:|---:|---:|
| Causal | 3.52539 | 3.50287 | 3.77552 /3.77879 | 173 |
| Shuffle | 3.51629 | 3.50252 | 3.61231 /3.60250 | 173 |
| Ordered | 3.51939 | 3.50042 | 3.60182 /3.59803 | 173 |

All six arms 0/96 free actual API outcomes and 0/24 strict all-four
groups each. Parsed nearest-observation baseline also 0/32 in each panel,
whereas actual CPython interpreter is 32/32. Held ordered reconstruction
teacher-force accuracy pooled 279 /281 /279 of 768 for causal/shuffle/ordered,
respectively; whole reconstruction 0/64 each. Autoregressive ordered span
exact 0/64 each, noncopy aligned 0/64 each (32 per seed). Ordered span training
improved teacher NLL vs causal, but almost all of that benefit was reproduced
with shuffled right context. Causal gap rollout aligned bytes 157 /71 /73
of 768 (causal/shuffle/ordered), suggesting negative transfer in that panel.
Causal gap noncopy correct 6/180, 9/180, 9/180 respectively; complete spans
0/64. Real code BPB is mixed across seeds and old constrained task scores
are unchanged/mixed. No candidate promotion, no semantic capability claim.
