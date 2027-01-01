# Actual CPython outputs from demonstrations

This follows the unified raw-byte model's failed zero-shot independent semantic
evaluation. Instead of binary truth guesses, the model sees the real callable's
first docstring line, two independently generated example calls and their
actual outputs, then an unseen invocation. It must freely emit the exact
Python representation of the result plus newline. No candidate list, target
length, AST, execution trace or oracle computation is given at inference.

- Train callable families: six functions from operator and heapq.
- Held callable families: three functions from statistics and builtins.
- Each held pair differs in outcome but preserves the byte multiset of the call.
  The two members share exactly the same demonstrations; all test queries are
  excluded from training queries/support. This avoids simple histogram and
  fixed support-output shortcuts.
- Ordering ablation sorts raw query bytes only, preserving everything else and
  all the targets. Same model, initialization, order of batches and code replay.
  The ablation intentionally destroys query syntax; it is a lower-bound control,
  not a competent alternative architecture.
- Nearest demonstration and support-frequency response baselines do not compute
  the actual function. The trusted CPython executor supplies ground truth and
  achieves 100% by construction; it is not a learned model.
- Every optimizer step mixes answer-only behavior loss and loss on real CPython
  windows. The original 29,409-parameter UnifiedSequence has one byte decoder
  and starts from random initialization. No pretraining, paid compute or added
  task-specific heads. This is a limited API-behavior transfer experiment,
  not natural-language understanding or arbitrary Python execution.

Reproduce from the repository root:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.behavior_learning.run --steps 180 --seeds 263 269
PYTHONPATH=src pytest -q tests/test_behavior_learning.py
```

The raw result JSON preserves exact generated and true outputs in hex, seeds,
actual supervised-byte counts, training curves, source-separated code manifest,
pair panel hashes and wall times; first-seed checkpoints are compressed NPZ.
Runtime outputs depend on the local Python API versions.

An additional matched-data ordered arm applies a paired margin penalty to the
teacher-forced mean answer-byte losses of the true versus counterfactual output
during training only:
```text
L = 0.5 (L_behavior + L_code) + 0.5 mean(max(0, 0.5 + NLL_true - NLL_foil)).
```
It uses the same initialization, batches and update count but **extra forward
compute** for the counterfactual answer. This is an objective ablation and is
not equal compute. No foil is provided during free generation.

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.behavior_learning.run --steps 180 --seeds 263 269 --contrastive --out experiments/behavior_learning/contrast
```

## Actual CPU run

Two initialization/data seeds, three arms, 180 AdamW updates each: **1,080
actual updates**, 33,873 supervised behavior target bytes plus 552,960 code
target bytes (exposures, not unique byte positions). Every arm processed 11,291
behavior and 184,320 code targets across the two seeds. The contrastive arm
also scored counterfactual outputs. The 29,409 parameters were identical.
Evaluation aggregates two trained seeds against a fixed held panel; counts
are model/example evaluations, not independently sampled populations.

| Arm | Seen exact /192 | Seen both /96 | New families exact /96 | New families both /48 | New-family macro BPB | Real held code BPB | CPU training s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordered | 17 | 0 | 1 | 0 | 2.9398 | 3.6845 | 43.77 |
| Sorted query | 16 | 0 | 1 | 0 | 3.4881 | 3.6938 | 35.89 |
| Ordered + contrast | 16 | 0 | 2 | 0 | 2.8830 | 3.6951 | 64.04 |

Nearest-demo exact is 10/192 for seen and 12/96 for unseen, on the
identical support/query panel. Majority-demo exact is 12/192 and 2/96.
The ordered model has lower answer NLL in unseen function families than
the order-destroying control, but no paired free-generation advantage.
The added contrastive objective does not change this failure. **No promotion.**
Source-separated function families still include train/eval calls from the
same Python runtime; tiny controlled integer-list inputs do not establish
real-language comprehension. Docstrings and support demonstrations are
provided, and source code bodies are not given in this protocol.
All three first-seed NPZ files were independently reloaded and reproduced the
full exact evaluation dictionaries. Four regression tests passed; Ruff passed.
