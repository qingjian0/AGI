# Continual-learning repair on the existing unified hybrid

The historical lesson 303/305 (original 983–1038) observed catastrophic
forgetting after sequential adaptation. The newer HybridModel at 71c9b470
shares its row scorer and byte generator; its existing training run did not
compare continual retention. We keep the architecture, use five fresh seeds
and evaluate a paired frozen initial model, new-only fine-tuning, and 25% replay.
Initial training is the existing 160-step joint objective; adaptation resets Adam
identically and uses 120 steps, 64 supervised targets per step in each arm.
Replay uses the same first 48 new examples and 16 old targets, rotating
memory/transition/evidence/old code. New-only uses all 64 new examples.
Equal target count, not equal system-time or equal new exposure.

The old held-out file is evidence_calibration.py. The new domain is three
repository Python test files, with two disjoint withheld test files as evaluation.
The panels and adaptation examples are fixed per seed across arms. Sources have
hashes in every results row; overlapping windows and repository boilerplate
mean this is NOT independent-domain natural-language evidence. Accuracy denotes
argmax single-byte/binary target accuracy. BPB is bits per target (for code:
bits per byte). Memory is a controlled overwrite task, and transition inputs
supply coordinate-match features. No external pretrained weights or paid GPU.

| Panel | Frozen initial | New-only | 25% replay |
|---|---:|---:|---:|
| New code BPB (lower better) | 3.9974 | 3.4946 | 3.4777 |
| Old code BPB | 3.5078 | 3.5341 | 3.4741 |
| New code accuracy | 37.140% | 42.660% | 42.903% |
| Old code accuracy | 41.345% | 40.606% | 41.881% |
| Old overwrite accuracy | 100% | 100% | 100% |
| Old transition accuracy | 100% | 100% | 100% |
| Old evidence accuracy | 89.111% | 89.111% | 89.111% |

Five-seed frozen initial-to-replay new BPB gains: 0.423, 0.596, 0.440,
0.582, 0.557. Old code BPB regression: +0.024, -0.088, -0.044, -0.001,
-0.060. Predeclared local gate in config.yaml passed all five (gate.json).
New-only already improved new code significantly and the baseline has no large
forgetting on these small retained tasks. Thus this is a measured modest
replay benefit, not proof that historical catastrophic forgetting has been
solved. Compare replay on harder old/new conflicting concept assignments,
larger domain shifts, fixed byte quotas, and actual old/new raw arithmetic
tasks next. Do not promote as general continual learning.

Run from repository root with train extra:
`python experiments/continual/run.py > experiments/continual/results.jsonl`.
2,000 actual optimizer steps = 800 initial + 1,200 adaptation. Seed 271
adapted state dictionaries for both arms in new_only_weights.npz and replay25_weights.npz (exact float32 arrays, no pickle);
rerunning the script writes the JSON versions. Preserve existing result file
when running different budgets. Data hashes pin the observed source snapshot.
