# Shared pair representation and transfer to relation composition

05/15/21 constrained positive-transfer probe. Built after latest main 192a6ff
(checkout, existing prior studies inspected); isolated opt-in learner using NumPy.
No external pretrained weights. 8-bit object vectors: each seed permutes all 256
possible codes, separates 80 source, 80 target training and 96 target test codes
with no object overlap. Source labels encode parity of differences on a hidden
pair of coordinates (uniform among 28 candidate coordinate pairs). Target label
is XOR of two such pair relations. Thus the *task* changes and objects are held
out, but the same latent pair law is deliberately transferable. Fixed
absolute-difference encoding supplies pair symmetry and the target XOR
composition is supplied explicitly. Only the pair relation map is learned, not
the composition architecture or new mathematical operator.

All arms share 161 trainable parameters, initialization, target observations,
and 16 target examples/update. Transfer pretrains on 150 source minibatches
and resets Adam moments before 30 target updates. Unrelated control pretrains
on the same source objects with a different hidden coordinate pair, disjoint
from the target law. Fresh sees 30 target updates. Target-only sees 180
updates, matching total optimizer updates, not number of pair evaluations
(target evaluates two pairs per label). Test has 4096 paired episodes/seed,
same across arms/checkpoints; repeated checkpoint evaluations not independent.
Five seeds and 2,850 updates in total. No validation-based tuning.

| arm | target step 0 | target step 30 | total steps at endpoint |
|---|---:|---:|---:|
| related transfer | 90.61% | 96.31% | 180 |
| unrelated transfer | 49.61% | 49.57% | 180 |
| fresh | 50.21% | 50.48% | 30 |
| target-only | 50.21% | 50.48% | 180 (52.48% at 180 target steps) |

All five related-transfer seeds beat fresh and total matched controls;
weakest seed at endpoint 85.2%. Source pretraining helps under shared-law
assumption; unrelated labels remove advantage. An explicit analytical
candidate enumeration of the known 28 possible coordinate pairs attains
100% after one target minibatch across seeds, so the learned model is not
competitive with the strongest known-family solution and is not promoted.
Analytic comparison for unrelated uses only target labels (source labels
from deliberately unrelated law are not informative about target). No evidence
of learning unknown families, variable count changes, semantics or generalized
positive transfer. Fixed architectural priors may be essential. A future study
should remove the supplied XOR composition and test independent relations,
rather than re-running this synthetic success.

Run from repository root:
```
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python experiments/relation_transfer/run.py
PYTHONPATH=src python -m pytest tests/test_relation_transfer.py
```
JSON gives per-seed counts and candidate support; seed13 learned weights stored
in parameter order; all arms initialized independently from identical seed.
