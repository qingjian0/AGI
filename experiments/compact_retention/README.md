# Lossless compact replay versus no-replay embedding anchor

Three CPU seeds (13/29/47), the same Core(24), 60 joint warm updates
per seed using state.py byte windows, typed graph and partial rule tasks.
The target is synthetic unseen high-ID eight-symbol 2-hop cycles, evaluated
at depths 2/4/6. All arms share each seed's warm weights and exact target
batch ledger. Target84 and target120 are equal-target/optimizer-budget
controls. Full and packed replay use identical 84 target then 36 old
updates (12 warm batches per old task); no new old labels. Anchor uses
120 target updates plus 10*MSE against frozen FP16 old embeddings.
The target ledger uses separately seeded batches, so compare within this
study, not absolute means from the previous replay experiment.

Packed replay casts only exactly byte-valued long/float32/bool tensors to
uint8, preserves dtype and shape in a JSON header, and compresses each
batch via zlib. All three packed checkpoints are **bitwise identical** to
full replay, including every parameter; this is a storage optimization,
not a change in training information. Pack retains an average 15,643 B
including compressed headers vs 142,848 B raw tensors (9.13x). Only one
decoded batch (max 4,992 B numeric tensor payload) is needed at a time.
Harness retains full data for the comparison; these are persistent
algorithm tensor/blob budgets, not measured peak RAM. Python container
metadata, zlib workspace, training activations, optimizer/parameters and
common dataset generation are excluded. Anchor stores 12,288 B FP16
embedding snapshot; no replay.

| Arm | Code BPB | Extra file BPB | Rule correct /1024 | Graph3 /512 | Target6 /512 |
|---|---:|---:|---:|---:|---:|
| Warm | 4.318 | 5.378 | 1012.0 |122.0|260.7|
| Target84 |6.077|7.297|900.3|133.3|477.0|
| Target120 |6.096|7.278|892.0|132.0|484.3|
| Full |4.966|6.325|1004.7|240.7|478.3|
| Packed |4.966|6.325|1004.7|240.7|478.3|
| Anchor |6.091|7.383|921.3|135.0|475.7|

Average packed compile 6.46 ms, decode 3.21 ms across 36 batches.
Observed training times full .458s and packed .401s; times in a shared CPU
environment are noisy, no throughput improvement claimed. 1,872 actual
Adam updates (180 warm + 1,692 post-warm). The two real code holdout files
are distinct files in the same repo (capacity.py, raw_numeric.py), not
independent repositories. All arms use same Core weights/parameter count;
equal update count does not equal identical FLOPs across distinct tasks.
Even replay does not retain baseline BPB; anchor fails to outperform
target120 on code and new target depth6. No promotion or AGI claim.
Application limited to exactly byte-valued observed tensors, explicit
schema and lossless compression; ordinary continuous replay requires a
different representation.

Reproduce from repo root with CPU training deps:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.compact_retention.run
PYTHONPATH=src:. python -m pytest tests/test_compact_retention.py
```
