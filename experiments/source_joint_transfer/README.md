# Source-conditioned outcome transfer on the same joint checkpoint

Starting from the first-seed archived 32-width `delta_joint` checkpoint,
both arms perform 60 actual AdamW updates at learning rate .001 with identical
calls, answer labels, ordering, and four old-language rehearsal samples/update.
Four new task rows/update comprise two direct result completions and two
binary comparisons from a changed-output, same-byte-multiset pair.
The source arm prefixes the actual local CPython function source, while the
control uses calls alone. The source arm therefore consumes more input bytes,
not equal compute. Neither arm uses held function labels in training.

Training functions are `fnmatch.fnmatchcase`, `statistics.multimode`, and
`urllib.parse._splitparams`. Evaluation uses different functions from
different modules: `calendar.weekday`, `string.capwords`, and
`textwrap.shorten`. The calendar weekday semantic family is different from
the original model's isleap task. Training sources, held source hashes,
base and updated checkpoint SHA256s, old language source/split manifest,
loss curves, timing and results are recorded. Output behavior labels are
from allowlisted local CPython calls only. No hidden oracle or AST role input
in the neural model. Single-seed pilot, not a robust multi-seed claim.

| Model | Direct exact /48 | Direct macro BPB | Binary exact /48 | Binary paired exact /24 | Binary macro BPB | Old language BPB |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 0 | 7.057 | 25 | 2 | 1.323 | 3.899 |
| Calls only + rehearsal | 0 | 7.431 | 25 | 1 | 1.303 | 3.897 |
| Source + rehearsal | 0 | 7.445 | 23 | 2 | 1.178 | 3.876 |

Old memory exact counts are 10/32, 11/32, 10/32; correction 15/32,
11/32, 14/32; semantic 13/32,15/32,13/32, respectively. Source-conditioned
training took 7.36 CPU seconds, versus 2.59 seconds calls-only. Lower binary
loss does not improve exact unseen-function semantic behavior; direct
generation continues to fail and its byte loss regresses. No default
change or capability promotion.

Reproduce from repository root (requires CPU PyTorch and original NPZ):
```
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.source_joint_transfer.run
```
