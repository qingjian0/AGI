# Matched joint continuation on real CPython code
This experiment follows the c37bedd stdlib benchmark, not an isolated symbolic
training run. It reuses AutoWriter(24) and the existing byte, graph and rule
heads, including their explicit task selection. The new candidate is a
training-only integral controller on the exponentially smoothed old-code
cross entropy, targeting 103% of the final 24 warm training losses. It adjusts
the old-code CE coefficient in [0.25, 2] with rate .1, from .25. It never
observes held data. Compare a fixed 1.0 coefficient and the conventional
sample-share coefficient .25. New code, graph, and rule weights stay
.75, 1, 1 respectively. These are not equivalent gradient magnitudes.

For each fresh seed 121/131/141, warm the same model for 120 steps on four
CPython modules (64 windows/update, with 64 graph and 64 rule examples).
Clone weights and Adam state. All three continuation arms receive the same
120 updates, exact same drawn old/new 16/48 code windows, 64 graph, 64 rule
examples/step. Training files are distinct between old and new. 450,087
possible 11-byte windows (236,337 old, 213,750 new), sampled with replacement;
four held modules (csv, ipaddress, pprint, tokenize) have 2,048 fixed
evaluation windows each, exact 10-byte contexts disjoint from all training
contexts. These are independent modules within CPython, not broader language
semantic tasks; the held BPB measures generalization before/after continuation,
not specific recovered knowledge of each old file. Source SHA256 and platform
versions in results.json. Three 120-step warm starts plus nine 120-step
continuations = 1,440 actual Adam updates; same 30,899 parameters, batch
exposure and forward/backward call counts per continuation. CPU wall time
recorded (shared host, not dedicated timing). Seed-121 three checkpoint
reloads reproduced scores exactly.

| Mode | Four held module macro BPB (3 seeds) | Graph 3 / 6 / 12 correct mean of 512 | Rule mean of 1024 |
|---|---:|---:|---:|
| Warm (pre-continuation) | 4.2117 | 391.3 / 200.7 / 5.0 | 1024 |
| Matched joint | 3.9414 | 411.7 / 235.3 / 7.3 | 1024 |
| Fixed old emphasis | 4.0497 | 412.7 / 236.0 / 8.0 | 1024 |
| Feedback old emphasis | 3.9435 | 411.3 / 235.3 / 7.3 | 1024 |

All three joint arms improved average held BPB and short graph performance
relative to warm. The adaptive coefficient remains near the lower bound
(final .2534/.2672/.25), providing **no** advantage over matched joint;
fixed stronger old emphasis harms held BPB. Depth-12 remains very poor:
7.3/512 in the adaptive and baseline arms. Rule task saturated before
continuation. No promotion, no generalized memory/semantic claim.

Reproduce from repository root with CPython 3.12.16, CPU PyTorch 2.16.0,
numpy: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.real_joint_recovery.run`.
`PYTHONPATH=src pytest tests/test_real_joint_recovery.py` (2 tests).
