# Learned latent law hypotheses: preserve versus resample

Previous dense/stochastic kernel induction lost distinctions under repeated
execution; the exact persistent-law reference only handled supplied analytic
hypotheses. Here **all** 96 expert maps and their prior weights are learned
from scratch, using observed support pairs to form an episode posterior.
The learned bank contains no affine or square formulas, coefficient labels,
or operation labels. For expert k, let P_k(y|x) be its learned categorical
row and q_k ∝ exp(prior_k) ∏ P_k(y_i|x_i) for observed pairs.

Two matched training arms have identical parameterization, initialization,
support/query exposures, final targets, AdamW schedule and loss. A persistent
arm predicts ∑ q_k P_k^d; the direct posterior-averaged neural transition
baseline predicts (∑ q_k P_k)^d. They have the same learned parameters and
information access, not identical FLOPs. Training uses differentiable soft
expert maps and final-only labels (depths 1–3); no intermediate trace
supervision or hard straight-through approximation. Evaluation compares both
soft rollouts and hard expert maps (row argmax), separately recorded. A
frozen-weight inference swap tests the causal effect of changing only the
execution rule, not changing trained weights.

The generator is a controlled, finite 12-state task: one hidden affine law
repeated per episode, trained slopes 0,1,2,4,5,6,7,8,10,11 (including constants
and nonbijective slopes). Test includes same slopes with held support-key
sets, unseen nonbijective slopes 3 and 9, and a square family never present in
training, including overlapping special cases such as constants. Four distinct
observed keys; each of the two query starts lies outside those keys. Train/test
support sets split by bit-mask modulo five; depth 1,4,8,16. The known-family
analytic oracle enumerates affine and square laws matching support pairs and
returns a point only if all compatible laws agree at the queried endpoint.
It is not a neural competitor nor a claim of autonomous discovery.

## Actual CPU results

3 seeds × 2 arms × 600 = 3,600 actual AdamW updates; 172,800 training
episodes, 345,600 final-query exposures, 13,920 learned parameters each,
36,864 held query evaluations per decoder mode (paired starts, reused
across matched arms; not independent across modes). Each seed's train and
test manifest hashes agree across arms. Six NPZ weights recorded.

Hard-map inference, pooled over three seeds:

| panel | resampled correct /1536 | persistent correct /1536 | oracle covered correct /1536 |
|---|---:|---:|---:|
| seen depth16 | 1065 | 1134 | 1303 |
| held slope depth16 | 381 | 433 | 1400 |
| held slope depth4 | 418 | 371 | 1405 |
| square depth16 | 708 | 637 | 1125 |

For distinct true endpoints, held slope depth16 strict paired correct rises
14→38/645. However, this gain is partly attributable to persistence at
inference: on the resampled-trained frozen weights, swapping to persistent
inference gives 459/1536 and 52/645, better than separately trained
persistent (433/1536 and 38/645). Swapping persistent-trained weights back
gives 379/1536 and 23/645. Seen depth16 analogous frozen gains
1065→1143 (resampled-trained) vs 1134→1026 (persistent-trained). All six
NPZs exactly reproduce original panels; swapped audit is 36,864 additional
query evaluations per decoder mode, not new training. The learned bank
still performs poorly on unseen slope and square families; no promotion.
Hard expert identity is a prior, not autonomous discovery of a new operator
family; state IDs and repetition count provided, not raw-byte understanding.
Absolute results are conditional on a small fixed vocabulary and support
format.

Reproduce:
`PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.latent_law_induction.run`
then `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.latent_law_induction.audit`.
Tests: `PYTHONPATH=src:. python -m pytest tests/test_latent_law_induction.py`.
Two tests pass, Ruff clean. All free CPU.
