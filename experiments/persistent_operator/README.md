# Persistent hidden law versus resampled transition

The preceding learned kernel study found contraction after repeated soft
transitions, while hard permutation sharpening preserved distinctions without
recovering the correct law. Another possible cause is loss of *which law
is active*: if a deterministic episode law H is unknown but fixed, the
correct predictive distribution is

    p(y | x, observations, chain) = sum_h p(h | observations) 1[y = f_h,chain(x)]

rather than multiplying stepwise marginal transition matrices. Expectation
and matrix multiplication do not in general commute. For instance, with
equal posterior mass on identity and swap, two applications are always
identity, but the resampled kernel predicts both endpoints equally.

Formal opt-in helper `agi_ai.persistent_operator` validates finite maps,
weights, operation indices and start state. This is an exact enumeration
reference, not a learned state representation or scalable inference scheme.
The family and operation IDs are externally specified. Memory grows with
the number of complete hypotheses, and evaluation costs O(H * depth).
Compare the same finite posterior with the resampled comparator. See
[Bayesian model-based RL survey](https://arxiv.org/abs/1609.04436)
for established model-uncertainty context; this is not an originality claim.

## Actual experiment

Free CPU, no training. Five independent seeds, 256 worlds each, four
conditions (affine or quadratic generators, one or two observations per
operation), two distinct query starts, five depths, two arms: 5,120 world
conditions and 102,400 individual query-setting evaluations. Candidate
maps are all affine maps modulo seven, including constants. Clean support
pairs, no true parameters given. Quadratics are explicitly outside the
candidate family. Two supports uniquely determine an affine map but do not
establish that the true law is affine.

At depth 16 (2,560 individual queries per condition and arm):

| condition | fixed correct | resampled correct | fixed NLL | resampled NLL |
|---|---:|---:|---:|---:|
| affine, one pair | 721 | 709 | 1.81638 | 1.88377 |
| affine, two pairs | 2,560 | 2,560 | 0 | 0 |
| quadratic, one pair | 607 | 663 | 2.00630 | 1.89428 |
| quadratic, two pairs | 430 | 430 | 22.98987 | 22.98987 |

In the ambiguous in-family case persistent hypotheses improve proper scoring
but not strict pair accuracy (172 vs 208/1280): no universal accuracy claim.
For quadratic laws with two observations every query is accepted at confidence
>=0.9, with 2,130/2,560 incorrect in both methods. Capacity to preserve a
law does not certify the hypothesis family. No neural model promotion.
NLL clamps zero probability to 1e-12 to keep JSON finite. Results contain
each seed/panel's counts and scores.

Reproduce: `PYTHONPATH=src python -m experiments.persistent_operator.run`.
Tests: `PYTHONPATH=src pytest tests/test_persistent_operator.py`.

Independent review confirmed the count and information matching. Query
starts can overlap support keys; condition worlds are not all independent
across modes, depths or support conditions. No timing comparison is claimed.
A finite-weight overflow edge case was fixed by scaling by the largest
weight before normalization; the executed experiment uses equal unit
weights, so its results are unaffected.
