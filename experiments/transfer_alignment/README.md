# Recovering a shared hidden coordinate permutation

The earlier structural-transfer probe failed when one operand was permuted.
Here the model receives supervised source tasks and separate labeled
calibration tasks from a new environment. The explicit hypothesis is that
a fixed unknown permutation of one operand is shared by every task in that
environment. The outer-product feature family, operand dimension and
subspace rank remain supplied, not autonomously discovered.

Let U and V be independently estimated orthonormal relation bases,
reshaped to d row blocks of size d x r. Under the hypothesis
V_i = U_{p(i)} R, with R an unknown orthogonal basis rotation,
V_i V_i^T = U_{p(i)} U_{p(i)}^T. Match the row projectors by minimizing
the sum of squared Frobenius discrepancies using a Hungarian assignment.
This recovers the permutation from observed labels, not oracle metadata.
Ambiguous row-projector signatures may prevent unique identification.
A separate validation panel chooses between aligned, unaligned source,
target-calibrated basis, or raw ridge. The new evaluation task's labels
are used solely for fitting its coefficients.

Five seeds, 24 source tasks x384 responses (9216 labeled observations per
seed); for each environment, 16 calibration tasks x192 labels and 8
separate validation tasks x64 labels: 3584 additional environment labels.
24 fresh target laws per environment/seed, 32 target support labels below,
256 held-out observations. 480 independent target laws; 12000 paired
condition/arm rows over five budgets and four environments. Ridge penalty
one everywhere. Raw ridge does not exploit source or environment labels;
target-basis control uses identical environment calibration, but not source
labels. Source-only vs aligned isolates whether the extra environment
information can rescue the shared representation. Cost is not comparable
to a target-only one-shot problem. No gradient updates.

| Environment, 32 support | Raw ridge | Unaligned source | Target basis | Aligned | Validation selected |
|---|---:|---:|---:|---:|---:|
| Related | 2.79409 | .008024 | .019296 | .008024 | .008024 |
| Fixed hidden permutation | 3.14531 | 4.44045 | .023371 | .008678 | .008678 |
| Unrelated | 3.32758 | 4.78508 | .022927 | 4.55587 | .022927 |
| Different permutation per task | 2.96886 | 4.24144 | 4.18021 | 4.16784 | 2.96886 |

Fixed hidden permutation: all 60/60 coordinate correspondences recovered,
aligned MSE about 512x lower than unaligned, 362x lower than raw ridge,
and 2.69x lower than target-basis-only. The validation gate selects
aligned in all five permuted seeds, target basis in unrelated environments,
and raw in per-task changing environments. No claim of universal abstention
or transfer; the gate has extra labeled validation information and assumes
that calibration and final tasks share a regime.

## Independent calibration budget sweep

Separate random seeds (+1000) with nested environment calibration tasks
and sample prefixes; each condition shares 24 held target tasks per seed.
32 target support labels, 256 held outcomes per task, no validation gate.
Calibration budgets reduced to 4/8/16 tasks and 48/96/192 labels each.

| Calibration tasks x labels | Permutation coordinates correct /60 | Target basis MSE | Aligned MSE |
|---|---:|---:|---:|
| 4 x 48 |44 |3.02139 |1.65716 |
| 4 x 96 |60 |2.12504 |.007819 |
| 8 x 48 |53 |2.62908 |.78013 |
| 16 x 48 |57 |2.14882 |.30437 |
| 16 x 192 |60 |.018371 |.007819 |

4x96 labels sufficed in all five budget-sweep seeds, reducing calibrated
target-basis error about 272x under the supplied permutation family, but
4x48 fails substantially. The threshold is post-hoc and not a guarantee.
The changing-permutation counterexample is decisive: arbitrary new
permutation per task destroys the shared environment prior. No default
promotion. Stored source basis size is 576 FP64 values; calibration fitting
requires environment examples. Weights include estimated, not oracle,
permutation and aligned basis.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. python -m experiments.transfer_alignment.run
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. python -m experiments.transfer_alignment.budget
PYTHONPATH=src python -m pytest tests/test_transfer_alignment.py
```
