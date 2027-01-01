# Paired program behavior

The experiment asks whether a randomly initialized shared AutoWriter can predict
the parity of a generated Python function's return value from its source and
an input encoded in a trailing comment. Each pair swaps the two return values
while preserving the byte multiset and has opposite labels. Labels are obtained
by executing only the restricted, locally generated templates.

## Protocol

- 2,048 training pairs and 512 held-out pairs, seeds 51, 71 and 89.
- Training uses an if statement. Held-out programs use a conditional expression
  and a renamed argument. This measures a combined syntax and behavior shift.
- The byte model processes adjacent byte pairs in sequence, with space padding
  to at least 96 bytes. A classifier reads the resulting memory.
- Each run trains for 300 Adam steps with 16 pairs per batch. Joint training
  additionally predicts the next byte of Python's local `ast.py` using the
  same Core. The sorted control removes byte order.
- A separate parsed-feature MLP receives the input, threshold and both return
  constants in fixed slots. It learns the classification from these features.
  The parser supplies structure explicitly, so this is a diagnostic comparator.
- The low-weight experiment sets the auxiliary loss weight to 0.05. Its byte
  evaluation uses windows from a different local standard-library file, `csv.py`.

## Results

| Model | Held-out correct, seeds 51 / 71 / 89 | Both correct per pair |
| --- | --- | --- |
| Behavior only | 500 / 706 / 625 of 1,024 | 19 / 286 / 188 of 512 |
| Joint, weight 1 | 512 / 512 / 512 of 1,024 | 0 / 0 / 0 of 512 |
| Sorted bytes | 512 / 512 / 512 of 1,024 | 0 / 0 / 0 of 512 |
| Parsed-feature MLP | 1,024 / 1,024 / 1,024 of 1,024 | 512 / 512 / 512 of 512 |
| Joint, weight 0.05 | 512 / 512 / 512 of 1,024 | 0 / 0 / 0 of 512 |

Low-weight joint held-out BPB is approximately 3.616 / 3.565 / 3.539.
Raw metrics are in the adjacent JSON files.

## Interpretation

Behavior-only results vary substantially by seed. Both joint settings fail to
solve the held-out pairs in this setup. The sorted control has identical inputs
within each pair, so it cannot distinguish their labels. The parsed comparator
shows that explicit branch structure suffices for this restricted task. These
results do not establish general program understanding or prove that all joint
training methods fail. The experiment uses fresh initialization, no previous
checkpoint, and does not measure retention of earlier capabilities. The two
local Python files and Python version can affect BPB.

## Reproduce

From the repository root with PyTorch installed, run

```bash
PYTHONPATH=src:. python -m experiments.behavior_joint.run
PYTHONPATH=src:. python -m experiments.behavior_joint.structured
PYTHONPATH=src:. python -m experiments.behavior_joint.weighted
PYTHONPATH=src:. python -m pytest tests/test_behavior_joint.py
```
