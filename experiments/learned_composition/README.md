# Learned operation-conditioned composition, beyond supplied XOR table

Five seeds, 3,750 Adam updates from scratch across five arms. Disjoint source,
target training, and test object codebooks. 173 parameter slots (fixed-table
control's 12 table logits unused); absolute pair difference and operation IDs
remain supplied and only the three 4-logit truth tables are learned from
composed targets. Source uses one pair and target two pairs. Related source
150 updates then target30; same budget target-only180 sees more target labels
and pair work; not matched FLOPs. Unrelated source has disjoint latent
coordinate pair. 20,480 held examples; shifted test uses a different latent
coordinate pair, same object test book. Strong analytic baseline knows the
candidate coordinate pair family (28) and truth table in advance.

| arm | held correct |
|---|---:|
| related source + 30 target | 18398/20480 (89.83%) |
| fresh 30 | 13688/20480 (66.84%) |
| target only 180 | 13688/20480 (66.84%) |
| unrelated source +30 | 13184/20480 (64.38%) |
| supplied composition diagnostic | 100% |
| known catalog analytic | 100% |

All five related seeds improve but shifted coordinate law only 58.85%.
This supports learning discrete composition weights with transferable latent
pair law, **not** autonomous discovery of operator categories or open-ended math.
No default promotion. Save per-seed rows, learned logits and seed13 weights.
Reproduce with `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python experiments/learned_composition/run.py`
and `PYTHONPATH=src python -m pytest tests/test_learned_composition.py`.
