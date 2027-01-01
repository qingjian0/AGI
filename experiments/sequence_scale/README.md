# Matched longer-training continuation (seed 151)

Two joint-trained seed 151 checkpoints from the parent raw-byte task run each
receive 300 additional AdamW updates at learning rate .003, with fresh optimizer
state in both arms. These are continuation runs with optimizer reset, not
exact uninterrupted resumes. Identical new RNG-seeded batches, same four
tasks per update, identical context, loss aggregation, gradient clipping,
and held panels. Each model's final state dictionary reload is rescored
exactly. No fresh random init for these continuation arms; no paid compute.

| Model | Total updates | Language BPB | Semantic /32 | Memory /32 | Correction /32 |
|---|---:|---:|---:|---:|---:|
| GRU joint | 150 | 4.0510 | 14 | 13 | 8 |
| GRU joint | 300 | 3.6647 | 14 | 11 | 7 |
| GRU joint | 450 | 3.4991 | 14 | 14 | 10 |
| Delta joint | 150 | 4.0399 | 16 | 17 | 8 |
| Delta joint | 300 | 3.7201 | 14 | 18 | 6 |
| Delta joint | 450 | 3.5487 | 13 | 17 | 7 |

The language score improves on both arms, but this does not imply a
uniform increase in competence. Delta memory accuracy stays 17/32 despite
improved memory log loss, and unseen API semantics remain around chance
with deteriorating calibration (Delta semantic BPB 1.4642 -> 3.9332);
the correction result remains weak. The GRU arm has slightly better
held language BPB at 450 updates. One seed and the same repeatedly inspected
held panels provide diagnostic evidence, not independent confirmation of
architecture superiority. No default promotion.

Reproduce after parent run:
```sh
PYTHONPATH=.:src OMP_NUM_THREADS=1 python experiments/sequence_scale/run.py
```
