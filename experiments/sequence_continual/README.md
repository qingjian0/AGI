# One-head sequence model continual continuation

Continue the precise seed-151 delta_joint.npz checkpoint from the
unified_sequence experiment (29,409 parameters); **one initialization**,
three independent continuation data/holdout seeds 201/211/223.
Reset AdamW identically because the base artifact does not contain optimizer
state. 60 steps per arm, learning rate .001, clip 1.0, 8 identical correction
examples per step, no task selector/head. Old tasks are language, CPython
call labels, and synthetic memory. All three reuse fixed context-128 data
with source hashes in results.json. Four held panels of 64 samples per seed,
language from held modules with 32-byte overlap exclusion, semantics from
unseen callable families, synthetic memory/correction held 4 facts rather
than train 3. Fixed held evaluation pre/post. Greedy exact scores below
are genuine generated-byte outputs; the answer spans are one byte.

- Correction-only: all 60 steps with only the 480 correction answers.
- Front-loaded replay: 4 examples each old task first 30 steps, weight
  4/8 per old mean loss, then only correction for remaining 30.
- Mixed replay: 2 examples each old task at every step, weight 2/8.
- The two replay arms have identical ordered old and correction examples,
  identical weighted cumulative per-example exposure (before optimizer
  dynamics/clipping), identical 60 Adam steps. Old-task forward call count
  differs due to batch size; wall-clock cannot be assumed equal. Correction-only
  intentionally uses less compute and no old supervision.

| Mode | Held code BPB | Semantic BPB / exact | Memory BPB / exact | Correction BPB / exact |
|---|---:|---:|---:|---:|
| Warm | 3.9504 | 1.6301 / 80 | 2.6584 / 63 | 2.7854 / 64 |
| Correction-only | 3.9716 | 1.7831 / 77 | 2.5418 / 72 | 2.6482 / 68 |
| Frontloaded | 3.9077 | 1.8908 / 80 | 2.5496 / 70 | 2.6520 / 72 |
| Mixed | 3.9048 | 1.8709 / 78 | 2.5280 / 68 | 2.6460 / 68 |

BPB is mean across three seeds; exact counts are sums out of 192.
Replay improves retained language vs correction-only, but synthetic memory,
correction exact counts and held semantic BPB do not show a universal
advantage. Semantic held accuracy remains below chance in these panels,
and semantic BPB deteriorates in every arm. Replay has not solved learning
interference. No default promotion. Same checkpoint, not independent
architecture seeds. 540 actual Adam updates; all three seed-201 arm
checkpoints reloaded and independently scored exactly. CPU only.

Reproduce from repo root:
`PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.sequence_continual.run`
and `PYTHONPATH=src:. pytest tests/test_sequence_continual.py`.
