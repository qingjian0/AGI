# Learned raw-byte prefix event boundary and relative stack

This continues the previous learned scope chain, replacing the exact four-space
indent length assumption with a learned character gate. No parser labels are
provided at gate inference: it sees complete raw byte lines, encoded in a fixed
128-byte padded array. Newline segmentation is supplied. From one learned
scalar logit per byte (including padding; 257 nominal parameters), the candidate
forms a prefix membership vector
`m_i = product_{j<=i} sigmoid(theta[x_j])`. At hard inference gates threshold
at 0.5 and sum gives the predicted boundary. The matched bag baseline omits the
product. Both receive offline prefix-membership supervision, equal samples and
updates; no explicit whitespace byte ID is used by the gate at inference.
The absorbing first-stop prior is explicit and strong. This is a learned
boundary primitive, not an autonomous Python parser.

Two seeds × two arms × 300 AdamW updates × 64 raw lines; 1,200 updates,
76,800 line exposures. Training generated siblings/dispatch only, 1/4-space or
tab blocks. Held 3 independent seeds × four families × 8 CPython-verified
noncopy quadruples = 96 quadruples/384 unique prompt records per format.
Test 2 spaces, 7 spaces, tabs, and varying increment by depth. Fixed cap 16
from actual model output. Predicted count is used both to cut the prefix and
to rank indentation values before canonicalizing to four-space syntax.
The existing frozen learned lexical wrapper model, learned FrameRouter and
decimal arithmetic cell consume canonicalized source; event/statement
structure, explicit tail-call cue, stack lifecycle and numeral conventions
remain imposed by previous pipeline. No operand, reference output or answer
length supplied to candidate. Explicit oracle prefix is the same downstream
pipeline; it is not full Python accuracy. Direct old compiler rejects these
formats.

| 2 seeds × 4 formats | exact line count /52,224 | exact output /3,072 | strict /768 |
|---|---:|---:|---:|
| equal bag gate |6,144|0|0|
| prefix survival gate |52,224|3,024|756|
| explicit prefix oracle |52,224|3,024|756|
| prior fixed4 compiler | n/a |0|0|

All four trained gates reloaded hash-bound; 6,144 outputs and full panel
metrics replay exactly. Independent pass stress (3 spaces/tabs, 2×2 seeds,
256 outputs per panel) prefix 21,760/21,760 accurate but downstream outputs
only 528/1,024, strict132/256, same oracle. Thus robust indentation alone
does not resolve lexical recognition. Held formfeed at start of every line
is legal in Python but was not in training; one prefix seed yields 0/256,
other 256/256 due untrained byte gate initialization; oracle 512/512.

## Relative stack rather than global rank

Same frozen prefix gate on independent 96 quads per seed, new legal sibling
body indentation increments differ (2,7,3,9 cycling, rather than one global
width per depth). Global rank fails 0/768 strict0 despite exact 13,056/13,056
line counts. Relative-stack normalization using predicted counts alone
pushes on increase, pops to a previous exact rank on decrease, rejecting
invalid nesting without target labels. Learned gate+explicit relative stack
760/768 strict190/192, identical oracle relative. The stack is supplied,
not learned. This reveals the structural flaw in global rank mapping.

## Incremental novel format learning

Two original prefix seeds; each 40 updates with 64 formfeed-augmented
raw training lines from independent sibling/dispatch generator seed streams,
matched full-vs-one-coordinate update (160 updates total). Only coordinate
12 (formfeed) updated in sparse variant; other 256 logits exactly unchanged.
All old held format outputs maintained 3,024/3,072 strict756/768 per arm.
Novel leading formfeed 256/512 → 512/512 strict128/128, matched full
adaptation also perfect, but changes dozens of gate logits. This is a
tiny known newly encountered byte adaptation, not lifelong semantic
learning or arbitrary indentation inference; formfeed within indentation,
comments, multiline literals, blank lines, mixed tab-space indentation,
unbounded line length not validated.

Totals: 1,360 actual optimizer updates, 87,040 line exposures, 8 NPZ,
zero updates in frozen relative/pass/replay diagnostics. Main 12,288
prompt calls + primary replay 6,144 + extra 4,608 + relative 2,304 +
adaptation 7,168 + adaptation replay 7,168 = 39,680 total calls including
empty abstained arithmetic prompts. No paid GPU. Preserve all negative
results and explicit prior distinctions.

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_frame_boundary.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_frame_boundary.replay
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_frame_boundary.relative_stack
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_frame_boundary.adaptation
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_frame_boundary.verify_adapt
PYTHONPATH=src:. python -m pytest tests/test_learned_frame_boundary.py
```
