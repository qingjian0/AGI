# Predicting actual intermediate state at an observed execution boundary

Prior trajectory learning trained a second trace prompt; its trace formatting
improved without final execution. This experiment instead supervises the *same
causal hidden state and byte decoder* at the position ending the first actual
CPython call, before the next call has been observed. For the first-call
integer state v, we use auxiliary target byte v+192. This encoding and the
boundary are supplied at training time, not discovered by the model. No new
parameters or second output head. The model's normal greedy execution consumes
only the ordinary raw byte prompt, not the auxiliary target, state annotation,
correct answer or its length. No external weights or runtime interpreter.

Three matched arms per seed: final-only, actual first-call state, and a cyclic
within-batch rotation of the state labels (preserves label frequencies but
is not an independent random permutation and occasionally retains correct
labels). Each uses the identical example order, initialization, code rehearsal,
AdamW update count and nominal forwards; auxiliary loss weight 0 or .5,
code loss weight .5, final loss weight 1. The true state is extra supervised
information relative to final-only; shuffle controls its frequency/compute,
not causal intervention at inference. Using the same decoder means auxiliary
target bytes may compete with code predictions. The candidate does not
establish that the auxiliary state is causally used for execution.

Frozen held panels each have 24 pairs of different operation order with the
same prompt byte multiset and different actual answers; both answers contain
at least one non-newline byte absent from the entire prompt. Training excludes
all exact held prompts. Panels: seen two-call combination, withheld two-call
combination, unseen three-call depth. Deliberately limited grammar and named
operations from prior trajectory learning. Full programs are executed offline
by trusted CPython callables. This is not unrestricted programming. Prefixes
can recur across train/test; state accuracy may reflect lookup of observed
first calls. Greedy stops at generated newline or public 12-byte cap.

## Real CPU results

Two seeds 733/739, three arms, 320 actual updates per arm: **1,920 updates**,
29,409 parameters per run; 23,040 program exposures, 65,100 final answer
byte targets, 15,360 auxiliary byte labels across active arms, and 491,520
sampled real code target bytes (not unique bytes). Unique training prompts
1,486 and 1,470 by seed. Denominators below aggregate two model seeds over
identical 48-case held panels, not 96 independent test programs.

| Held panel | Final-only free exact | True state free exact | Rotated state free exact | True/rotated state exact |
|---|---:|---:|---:|---:|
| Seen /96 | 10 | 8 | 6 | 13 / 5 |
| Withheld composition /96 | 2 | 4 | 5 | 26 / 4 |
| Depth three /96 | 3 | 2 | 4 | 23 / 11 |

Every arm/panel scored **0/48 strict both-output-correct pairs**. Final-only
first-state code predictions all 0/96 (untrained auxiliary coding).
Parsed nearest training program control 1,8,0/96; first-call-only 4,4,10/96;
training majority 8,6,4/96; full interpreter oracle 96/96 by construction.
The oracle is not an admissible neural model and the parsed baseline receives
structured input unavailable to the raw-byte model. No stable superiority.
Held code BPB 3.5124 (final), 3.6134 (true), 3.5681 (rotate); teacher-forced
answer BPB also worsens in every panel for true state relative to final-only.
Actual supervision improves recognition of the first state over the rotated
control, but fails to increase complete free execution overall. No promotion.

Six actual NPZ checkpoints are hash-bound to result records and reproduce
all frozen outputs, state predictions and BPB exactly on CPU. The replay
diagnostic additionally counts correct first states and correct final answers,
including whether a first-call prefix was already seen during training.
All 288 first-call prefixes per arm were already present in training; the true-state arm got 62/288 states correct, but only 4 of those 62 cases yielded an exact free final answer (58 state-only). The rotated arm got 20/288 states and 1 both correct. Thus the auxiliary skill does not even demonstrate novel first-call prefix generalization, and does not imply successful downstream execution. Three regression tests cover true prefix labels, noncopy/disjoint paired
panels, and causal invisibility of subsequent calls.

Reproduce:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.observed_execution.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.observed_execution.verify
PYTHONPATH=src:. python -m pytest tests/test_observed_execution.py -q
```
