# Local transition supervision vs final-only induction

Continuation of `experiments/learned_state_operator`: a stochastic kernel can
contract distinct states, but forced hard assignment also failed on wrong rules.
This study changes the *training signal*, not the inference procedure. It uses the
same type of learned pair encoder and episode-local row-stochastic kernel.

- State space Z/12Z, three unknown operation slots per episode, five observed
  input-output examples per operation. Training draws affine slopes including
  zero and composite-ring nonunits; held slopes 3 and 9 are nonbijective. OOD
  square family is unseen, sometimes noninjective. No coefficient or operation
  category is provided to the learned model.
- The support-key combinations are stratified by a deterministic bucket; training
  and test use disjoint buckets. Two distinct test query starts are always absent
  from the first operation's support set. Paired output differences are separately
  measured because genuinely noninjective operations can merge starts.
- Three equal-parameter arms share initialization, episodes, final-only labels,
  schedule, and inference. Local arm adds weighted cross entropy on the true
  intermediate transitions of the first query. Shuffled arm uses the same
  intermediate label count but rolls output labels across episodes. This matches
  optimizer steps and inputs, not available correct labels or exact compute.
  Training-time trajectories are privileged generator-provided supervision; this
  is not autonomous discovery of states or raw-byte processing.
- Test depths 1,4,8,16; train depths 1–3. Test inference receives only observations,
  start, and operation sequence, never trace. Local transition metric is a
  separate teacher-forced diagnostic computed after actual rollout predictions.
- Strong analytic comparator enumerates all affine and quadratic tables on the
  same support pairs, propagating all possible outputs and abstaining unless a
  singleton result is determined. This intentionally provides the model family
  prior; repeated slots may make the conservative set too broad. No hidden
  coefficient is available to the comparator. It is not a learned competitor.

Reproduction (free CPU): `OMP_NUM_THREADS=1 PYTHONPATH=src:. python -m experiments.transition_supervision.run`
with numpy and torch installed. Unit tests:
`PYTHONPATH=src:. python -m pytest tests/test_transition_supervision.py`.
Each seed/arm records train and test SHA256 manifests, raw integer counts, and
parameters. NPZ weights use materialized state_dict arrays (no pickle).

## Actual run (2027-01-02)

2 seeds (701,709) × 3 arms × 600 AdamW updates = 3,600 actual updates,
230,400 training episodes. 45,296 trainable parameters in every arm.
36,864 held query evaluations, 18,432 paired test cases across arms (the same
paired tests reused within each seed). Train/test manifest hashes match for all
three arms within each seed. Two unit tests passed.

Aggregated over both seeds, all four test depths, per arm:

| Held panel | Final-only correct /4096 | Local correct /4096 | Shuffled correct /4096 | Analytic correct /4096 |
|---|---:|---:|---:|---:|
| Seen slope family, held support keys | 1433 | 1395 | 1407 | 3601 |
| Unseen nonbijective slopes | 719 | 740 | 707 | 3660 |
| Unseen square family | 1683 | 1570 | 1706 | 3467 |

Strict paired correctness conditioned on *different actual endpoints*:

| Held panel | Final-only | Local | Shuffled |
|---|---:|---:|---:|
| Seen slopes | 41/1066 | 42/1066 | 35/1066 |
| Held slopes | 23/1705 | 9/1705 | 7/1705 |
| Square | 47/526 | 51/526 | 45/526 |

Teacher-forced transition diagnostic on held slopes: 6480/29696 final-only,
5675/29696 true local labels, 5176/29696 shuffled. Seed 701 improved, whereas
709 regressed. The final-only objective and local objective have different loss
scales; their raw terminal losses are not an accuracy comparison. The local
labels offer a small average gain on one particular panel but fail to preserve
strict paired differences and do not improve transition inference consistently.
The analytic comparator is far stronger; on its non-abstaining subset all
answers are correct in this known-family environment. **No promotion.**
No claim of real-world language semantics, original general cognition,
GPU performance, or statistical significance from two model seeds.
