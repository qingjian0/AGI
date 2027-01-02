# Learned compositional scope routing with a small shared transition

This experiment isolates an executor mechanism **after** role/event
recognition. It does not parse Python or claim raw source understanding.
The separate scope acceptance panel establishes that actual CPython
binding remains the principal bottleneck.

## Mathematical mechanism

Input is a structured event stream: declaration, push, pop, local write,
ancestor write, read; each event supplies a variable ID and a literal ID
where relevant. The event type, variable identity, active-frame depth,
hard declaration placement at the current frame, and frame allocation
and clearing are given priors. An ancestor write in this abstract grammar
means updating the closest declaring ancestor even if the current frame
also declares that variable. This is not general Python scoping.

The candidate has exactly nine scalar parameters, three per operation
(local write, ancestor write, read). Let d be relative frame depth,
b=1[d=0], and e the declaration bit for this variable in this frame.
Each score is

    l(d,b,e)=w*d/(d+1)+c*b+p*e .

The normalization is softmax over existing frames in training; all
active frames including those without a declaration compete. No correct
write or read destination label is provided. A write gate for frame f
updates the literal distribution by

    M'[f,v] = (1-g_f) M[f,v] + g_f * one_hot(input_literal_index).

Read is a weighted sum of memories for the requested variable. Learning
uses only the two final operand-slot negative log likelihoods. Inference
compares the same soft model and a hard argmax gate (no re-training).
An explicit stack parser/oracle and the frozen subtraction cell supply
reference boundaries; the actual candidate picks its operands, then the
learned arithmetic cell returns the signed answer. No gold values,
true output length, or intermediate destinations are used at inference.

The baseline zeroes the declaration feature (same nominal nine weights,
three unused); a second control replaces e by the mean occupancy over
all names, so all nine weights can affect output but role-specific
occupancy is lost. Both controls use the same event stream, frame count,
memory layout, initialization and training batches. The explicit stack
oracle is stronger than these learned controls, and needs less storage.

## Actual training and independent primary tests

3 seeds (1811, 1823, 1831), 3 arms, 300 AdamW updates × 16 examples:
**2,700 actual updates**, 43,200 episode exposures, nine NPZ checkpoints.
Every seed has matched training batches and SHA256 digest across arms.
Train depths 1 and 2, four names, two-digit values; evaluation held seeds
99181 and 99191, 64 quadruples per panel (256 prompts), four depth/name
conditions, including depth 8 and 16 names. Held inputs use 4- or
6-digit values, and select answer changes and novel decimal digits absent
from the input literals without selecting on model outputs.
The primary event string includes numeric event/name codes; novelty
refers to literal values, not necessarily every serialized code byte.
Scope type intervention changes the assignment location but not values;
nuisance values swap separately. All four input multisets match.

Stored outputs are actual frozen-cell free strings, cap16/newline.
Numbers pool model predictions over three seeds, not independent inputs.
Each panel has 64 unique quads; denominator 768 outputs/192 model-quads.
The exact stack plus frozen cell is 768/768 in every panel.

| depth/names | no declaration free / strict | density free / strict | per-variable soft | per-variable hard |
|---|---:|---:|---:|---:|
| 1/4 |768/768,192/192|768/768,192/192|768/768,192/192|768/768,192/192|
| 2/4 |354/768,18/192|588/768,102/192|768/768,192/192|768/768,192/192|
| 4/8 |342/768,39/192|0/768,0/192|720/768,168/192|768/768,192/192|
| 8/16 |336/768,39/192|0/768,0/192|726/768,171/192|768/768,192/192|

Primary total: 256 unique quadruples / 1,024 inputs, 18,432 candidate
free outputs (9 models × 2 modes; repeated oracle evaluations separately).
Nine weights were reloaded for exact record replay in the audit scripts.

## Learned coefficient certificate

Let x=d/(d+1) with x in [1/2,1) for ancestors. With the local row
(w,c,p), w<0 and c+p>max(w/2,w/2+p) suffice for current declared target.
With the ancestor row (w,c,p), w<0 and
w+p>max(w/2,c,c+p) suffice for closest declared ancestor: any declared
ancestor beats all undeclared and current frames, and decreasing score
orders the declared ancestors by distance. For the read row, w<0,
c>w/2, c+p>w/2 and w+p>max(w/2,c) ensure current when declared,
otherwise nearest declared ancestor. All three learned candidate tables
satisfy each strict real-arithmetic inequality. With hard selection,
declaration placement and frame clearing given, induction over legal
events therefore recovers the exact stack routing, not merely measured
template performance. This does not extend to the soft-state version.
For finite FP32 depth up to 256, `certify.py` explicitly checks all
relative ages and both declaration bits. Minimum positive adjacent-age
margin across models is 9.5367431640625e-6; larger arbitrary depths may
tie from floating-point precision.

No speed/space advantage: a dense FP32 slot tensor occupies
4*F*N*L bytes with frames F, supplied variables N, and literal slots L
plus 4*F*N bytes for declaration flags. The arithmetic cell is an
existing 4,004-parameter model, not counted as new parameters. A
symbolic stack stores a single pointer per slot, much smaller.
The small number of learned routing scalars is not the total storage
and is not evidence of general intelligence. Scope discovery, variable
equality from bytes, arbitrary operations and raw source interpretation
remain open.

## Reproduction

From repository root with CPU PyTorch, NumPy and pytest:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_structural_generalization.run --seed 1811
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_structural_generalization.run --seed 1811 --density-only
# Repeat each with seeds 1823 and 1831; replay all nine:
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.scope_structural_generalization.audit
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.scope_structural_generalization.audit --density-only
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.scope_structural_generalization.certify
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest tests/test_scope_structural_generalization.py
```

## Frozen branch reentry and deeper-history audit

Independent generator (seeds derived from 100829) introduces two complete
nested call/return cycles before the final reentry, repeated local and
ancestor writes, frame reuse, and queries either before or after the
final pop. Depths 4 and 12, 8 and 16 variables, eight-digit values.
The 128 independent quadruples / 512 inputs have alphabetic event/name
codes, so each novel output digit is genuinely absent from the entire
serialized prompt. Every model runs each input in soft and hard modes:
9,216 measured candidate free outputs, plus repeated oracle reference
calls. This adds **no training**. All primary record outputs from each of
the nine NPZs reproduce exactly; the stress records are separate.

Each row pools three weights on the same 32 distinct quadruples (384
outputs, 96 model-quads); exact is free outputs, strict all four.

| depth/names/query | no declared soft | no declared hard | density soft/hard | candidate soft | candidate hard |
|---|---:|---:|---:|---:|---:|
| 4/8/after pop |186/384,18/96|162/384,15/96|0/384,0/96|318/384,66/96|384/384,96/96|
| 4/8/inside |0/384,0/96|0/384,0/96|0/384,0/96|384/384,96/96|384/384,96/96|
| 12/16/after pop |156/384,18/96|114/384,6/96|0/384,0/96|334/384,76/96|384/384,96/96|
| 12/16/inside |0/384,0/96|0/384,0/96|0/384,0/96|384/384,96/96|384/384,96/96|

The exact stack plus frozen arithmetic oracle also passes every stress
row. The soft-state degradation after pop matters: scope precision is
not automatic from a differentiable mixture even with a correct ranking.
Hard inference yields exact conditional routing if the event grammar and
identity/occupancy priors are true; no claim of a learned parser.
