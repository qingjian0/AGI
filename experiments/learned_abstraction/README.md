# Support-conditioned latent operation abstraction

The learner receives raw demonstration bytes followed by a two-operation
query. Operators are actual local CPython `operator` callables, with fresh
random aliases per episode; there is no operator ID, parser, calculator,
or candidate answer at inference. A paired counterfactual reverses the two
operations while preserving the input byte multiset and changing the output.
The model has the existing shared `UnifiedSequence` Delta state and byte head.

Each operation gets three example calls per episode. Train uses add/subtract/
multiply/xor, with four ordered compositions excluded. Held tests contain
separate episodes: seen combinations, excluded combinations, excluded
combinations plus a third unseen serialization, and OR/AND (operator families
absent from training). These are generated small integer problems, not
real-world general language understanding.

Candidate objective: final answer cross entropy + real CPython code loss,
each weight 0.5, and 0.2 supervised contrastive loss on the existing decoder
input state at the end of separate single-operation supports. Positive pairs
demonstrate the same operator in different formats, with independent random
aliases and operands. This is explicit extra operation-identity training
supervision, not self-supervised discovery. Control receives identical raw
examples, forwards and optimizer steps, weighting the extra loss zero.
Contrast has no new parameters or inference path. The model must still
learn to use the resulting abstraction in a composed query.

Two independent random initializations (311, 313), two arms each; 180
AdamW updates per arm, 8 actual two-operation answers, 8 auxiliary support
examples and 4 raw code windows of 128 targets per update. Held raw code
documents follow the existing 32-gram exclusion. Prompt identity is excluded
from training across all held panels. This does not imply underlying numeric
operands or finite truth-table entries never recur. Outputs are generated
up to 8 bytes, stopping on generated newline, with no supplied output length.
Strict pair rank is diagnostic teacher-forced mean answer-byte loss, and is
not free generation.

References: nearest support-example output and consistent-library execution
both receive extra supplied demonstration role/order metadata; the latter
also has all six candidate operator functions, including held families, and
abstains on ambiguous composed outputs. They are strong mechanism references,
not equal-prior neural competitors. The two learned arms have equal parameter
count and data/step/forward budget, except for explicit auxiliary labels.

Reproduce (with project train dependencies installed):
```
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_abstraction.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_abstraction.probe
PYTHONPATH=src:. python -m pytest tests/test_learned_abstraction.py
```

The separate read-only probe uses 64 independently generated support examples
per operation in format0 to construct normalized class-centroid references.
It evaluates 128 examples per operation in each of three formats, as well as
held legacy semantic/memory/correction tasks. This probe adds labeled
calibration examples and is **not** an autonomous inference capability.
Legacy tasks are held diagnostic probes, not trained/replayed in these
from-scratch arms. All weights are saved as non-pickle NumPy archives.

## Actual results

Four arms completed all 720 optimizer updates (29,409 parameters per model).
Total 5,760 final-answer presentations, 5,760 auxiliary support forwards,
368,640 code byte targets. Each panel contains 24 pairs per seed; aggregating
both seed-model evaluations gives 96 examples and 48 pairs per arm.

| Held panel | Free exact control | Free exact contrast | Both exact control / contrast |
|---|---:|---:|---:|
| Seen combinations | 6/96 | 4/96 | 0/48 / 0/48 |
| Excluded combinations | 1/96 | 0/96 | 0/48 / 0/48 |
| New syntax and excluded combinations | 0/96 | 0/96 | 0/48 / 0/48 |
| OR/AND absent from training | 13/96 | 10/96 | 0/48 / 0/48 |

All strict teacher-forced pair-rank counts were zero except the control
seed313 held composition (1/24). Consistent-library references
achieved 45/48, 47/48, 44/48, 47/48 exact in the respective four panels.
Nearest support references achieved 3/48, 3/48, 3/48, 15/48. These references
are held-data deterministic, not independent seed-model runs.

Code BPB: 3.6224 → 3.6433 (311), 3.6513 → 3.6610 (313).
All four models got 0/96 legacy semantic, memory and correction cases
(not trained in this trial).

| Latent class-centroid diagnostic | Control | Contrast |
|---|---:|---:|
| Format0 | 418/1024 | 551/1024 |
| Format1 | 386/1024 | 533/1024 |
| Unseen format2 | 404/1024 | 414/1024 |

The auxiliary representation is more separable across both *trained*
formats, but improvement does not robustly extend to new syntax (seed313
258→204/512). More importantly this separability does not transfer into
actual composed execution. Do not promote this objective or characterize
it as autonomous operation invention. Future experiments need to make
a reusable state contribute to computation directly, not merely classify
it with training labels.

Independent data audit: the correct final numeric value already appears among
visible demonstrations in 14/48 seen, 9/48 composition, 7/48 syntax, and
24/48 new-family cases. All answer digit bytes occur in raw input in
39/48, 42/48, 42/48 and 44/48 respectively. This is not hidden-answer
leakage (demonstrations are visible by design), but it prevents interpreting
this panel as evidence of generation outside the observed vocabulary.
