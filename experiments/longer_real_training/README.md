# Longer real-code and noncopy numeric training

This is a continuation of the previously published 307 NLL checkpoint of
`semantic_noncopy`, not a new architecture or fresh initialization. Both arms
use the same one-decoder, raw-byte recurrent/associative model and train on the
same new generated actual CPython arithmetic calls, real PSF-licensed CPython
source windows, and old Boolean/memory/correction tasks. The unused historical
33-parameter magnitude head receives no loss; the active core has 29,409
parameters. No external pretrained model is used.

The single paired-data-seed experiment compares 480 updates of constant
AdamW at 0.002 against 240 updates at 0.002 followed by a fourfold LR cooldown
(0.0005). Each arm saves the model, optimizer, update cursor, and explicit RNG
streams via the existing CPU checkpoint contract at step 240. Each then
creates fresh model and optimizer objects, restores the snapshot, asserts exact
weight equality and cursor, and performs its remaining 240 steps. Both arms
hash the complete training exposure and must agree. The checkpoint is local
and temporary; final compressed weights and exact-resume metadata are retained,
not the optimizer checkpoint itself.

The holdout consists of 80 same-family short calls, 80 longer calls, and 12
unseen comb/perm calls. Every pair has the same input byte multiset but
different answers; both answers require a digit absent from the prompt.
Training pools and current panels exclude 528 prompts reconstructed from the
inherited experiment's training and test panels. We retain the nearest training
call (numeric inputs parsed offline) and exact interpreter references. The
neural generator consumes only raw prompt bytes, terminates at its own newline
or a fixed 12-byte cap, and gets neither answer length nor candidate outputs.
The old bounded-answer diagnostic is separately named and is not free generation.

Training code documents and original held documents follow `SequenceData`.
A separate `textwrap.py` code holdout is screened against all training
documents at the 32-byte exact-substring level. Smaller overlaps can remain;
these are generated calls to actual CPython APIs, not unrestricted natural
language understanding. One data seed and a shared inherited initialization
cannot support a statistical promotion decision. This study asks if a longer
optimization trajectory and a cooldown improve actual generation and old-task
retention; it does not establish a novel learning theorem or general cognition.

Reproduce:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.longer_real_training.run --steps 480 --seeds 809
PYTHONPATH=src:. python -m pytest -q tests/test_longer_real_training.py
```

## Actual results (seed 809, CPU)

960 optimizer calls were executed across the two arms. Each received 3,840
numeric answer examples (12,622 answer-byte targets), 245,760 actual CPython
code-byte targets, and 960 answer-byte targets per old diagnostic task.
The exposure hashes were identical. Both restored cursor 240 and exact
weights from temporary 404,022-byte checkpoint files. Warm and midpoint
evaluation dictionaries were exactly equal across the arms. Timing was
150.17 s (constant) and 118.18 s (cooldown) under changing concurrent CPU
load, so it is not a fair throughput comparison.

| Held metric | Warm | Step 240 | Constant 480 | Cooldown 480 |
| --- | ---: | ---: | ---: | ---: |
| Same family free exact /80 | 4 | 4 | 4 | 5 |
| Long family free exact /80 | 1 | 2 | 2 | 3 |
| Unseen family free exact /12 | 0 | 0 | 0 | 0 |
| Strict paired exact /86 | 0 | 0 | 0 | 0 |
| Same-family macro BPB | 2.0993 | 2.1758 | 2.0742 | 2.0543 |
| Long-family macro BPB | 3.7964 | 2.4491 | 2.3638 | 2.3568 |
| Unseen-family macro BPB | 6.6631 | 5.7137 | 6.7589 | 6.2863 |
| Independent textwrap BPB | 3.6836 | 3.5872 | 3.5134 | 3.5409 |
| Old held code BPB | 3.7982 | 3.6634 | 3.5454 | 3.6084 |
| Old Boolean exact /32 (bounded) | 8 | 15 | 17 | 19 |
| Old memory exact /32 (bounded) | 0 | 3 | 2 | 4 |
| Old correction exact /32 (bounded) | 0 | 1 | 2 | 2 |

The nearest observed training call tied to supplied numeric roles scored
12/80 same, 7/80 long and 0/12 unseen; the actual interpreter is exact on
all 172. The fourfold cooldown slightly improved exact counts and most
bounded diagnostic counts over constant LR, but hurt held code BPB against
constant LR and all paired tests still failed. Neither arm approaches the
stronger reference. Longer training improved code loss and long-family
teacher BPB, but did not produce reliable free numeric execution.

**No promotion.** One data seed, a small fixed panel, and a constrained
arithmetic domain cannot establish a general advantage. Actual results and
both final NPZ files are included; their SHA-256 hashes are in results.json
and were independently recalculated after training. Two focused tests and
Ruff checks passed.
