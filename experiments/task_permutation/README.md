# Active per-task permutation recovery

The prior alignment technique required a shared fixed permutation in an
environment. Here each target law has an entirely fresh left-operand
permutation. We assume a supplied bilinear feature family and rank-four
latent law span, a learned source basis, and control of binary-sign input
interventions. No environment calibration samples or true permutation
are supplied. This is a model-based analytical probe, not autonomous
induction of the bilinear family.

Given W = P B(theta), use left all-ones vector: 1^T P = 1^T, so
the aggregate outputs estimate theta independent of P. Greedy D-optimal
right sign probes estimate theta from eight labels. For each subsequent
right vector b, observe the all-ones left response y0 and responses yi
with just left coordinate i flipped. Then (y0-yi)/2 estimates row i's
projection onto b. The coefficient estimate predicts each source row
signature. Select right vectors that maximize the smallest cumulative
squared separation between predicted signatures. A Hungarian matching
assigns observed row signatures to predicted row signatures. Refitting
in the aligned source basis uses all labels. A separate 16-label random
validation panel selects raw, unaligned, or aligned prior; all methods
then refit using those 16 labels. If summed source blocks lack full rank,
the mechanism rejects nonidentifiability (unit test).

Five independent seeds, each 24 source tasks x384 labels =9216 extra source
labels. Each regime/noise/seed has 24 independent target laws, 256 held
noise-free test outcomes, 720 base tasks. Budgets 37,63,89 labels including
validation, and adaptive versus random intervention schedules: 4320 raw
rows. Same-probe raw ridge sees identical target observations including all
interventions and validation; random-probe raw ridge is matched label count.
Unaligned source basis uses the same extra source labels; oracle permutation
is diagnostic only. All fits use explicit linear solves rather than Adam.
Source/target hypotheses differ from raw regression, so these are conditional
MSE improvements, not end-to-end efficiency or general intelligence.

| Fresh per-task permutation | Labels | Exact assignment /120 | Raw same probes MSE | Random-intervention aligned MSE | Adaptive aligned MSE |
|---|---:|---:|---:|---:|---:|
| Noise .05 |37|103|3.16498|1.31136|.06677|
| Noise .05 |63|120|2.32466|.018124|.0017598|
| Noise .2 |37|19|3.02620|2.91256|1.56508|
| Noise .2 |63|118|2.24863|.151405|.007078|
| Noise .2 |89|119|1.55700|see raw data|.004118|

At 63 labels and .05 noise: 1321x lower MSE than target-only same-probe,
1428x lower MSE than target-only random-probe, and about 10.3x lower than
random intervention alignment. At .2 noise, about 318x versus same-probe.
These ratios require the supplied one-sided linear permutation hypothesis,
learned source basis, and ability to design interventions. This is not
a claim of 1321x speedup or 1321x lower total labeling cost.

Outside-family controls deliberately violate the premise. At 63 labels,
.05 noise, both-operand permutation gives selected MSE 2.540 versus raw
same-probe 2.334 and random-probe 2.235; unrelated gives selected 2.837
versus 2.392 and 2.294. The gate often falls back to raw, but still fails
to prevent all negative transfer. Both changed probe distribution and
finite-sample gate errors can degrade results. No default promotion.

Run:
```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. python -m experiments.task_permutation.run
PYTHONPATH=src python -m pytest tests/test_task_permutation.py
```
Raw NPZ stores one row per condition/arm pair, with -1 for inapplicable
coordinate accuracy and NaN for unavailable oracle. Seed131 fitted source
basis included; weights cost 576 FP64 values.
