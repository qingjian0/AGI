# Transfer of latent relation spans across independent task laws

Each task has an independent random bilinear coefficient law. Inputs are
two independent 12-coordinate binary sign vectors; a supplied outer-product
map makes 144 features. The generating law lies in an unknown four-dimensional
subspace (supplied rank). Estimate coefficients for 24 source laws via
ridge regression and learn their span by SVD. Adapt a fresh target law
from 4–128 support examples; no target test labels participate.
This is a classical analytical representation-learning probe, not a
neural update or discovery of the bilinear feature family.

Five seeds, 24 distinct source laws ×384 noisy responses per source arm
per seed (9,216 extra labeled observations), 24 targets per regime/seed,
256 independently generated held-out points each. Related and unrelated
source arms have matched source & target budgets; raw ridge baseline
does not use source labels, so only target-label efficiency is compared
to raw. Random four-dimensional subspace and true oracle subspace are
diagnostics. The noise standard deviation in training is 0.1; test error
against noise-free latent output. Ridge penalty fixed at one for all arms.
The support-only leave-one-out selector chooses raw, hard projected, or
soft Gaussian-prior regression (I + 100 U U^T feature covariance) using
only available target support labels. No target test labels used for selection.
No inference on arbitrary symbol permutations is provided.

| Regime, support | Raw MSE | Learned MSE | LOO selector MSE |
|---|---:|---:|---:|
| Related, 8 | 4.15234 | 0.33501 | 0.33874 |
| Related, 16 | 3.88843 | 0.04093 | 0.04096 |
| Related, 32 | 3.40460 | 0.00867 | 0.00918 |
| Related, 128 | 0.56697 | 0.00181 | 0.00181 |
| One operand coordinate permutation, 32 | 2.82065 | 4.11198 | 2.99707 |
| Unrelated target, 32 | 3.09588 | 4.29219 | 3.28358 |

Conditional MSE ratios about 95x (16 labels), 393x (32 labels). These
are not speedup, data-budget ratio, general intelligence improvement, or
unconditional cross-task transfer. Learning the related subspace is valuable
under a shared latent law family; independent unrelated source, random
basis, and input permutation break transfer. LOO reduces negative transfer
but remains worse than raw on both shifted regimes. Source information
cost is substantial and explicitly logged, no promotion. The fitted
source basis stores 576 floating parameters (4,608 bytes FP64); target
weights additionally require 144 floats if expanded. No neural updates,
only supervised analytical solves and SVD. Raw target regression,
known rank/feature family, and oracle are retained as controls.

Reproduce: `OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/structural_transfer/run.py`.
Raw per-trial MSEs stored in raw_results.npz; weights_seed13.npz contains
two learned source bases. Summary per-seed/condition and validation log included.
