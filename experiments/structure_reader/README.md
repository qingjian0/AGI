# Learned structure reader

A supervised token-pointer model extracts four numeric roles from generated
Python programs: input, threshold, true-branch value and false-branch value.
A learned MLP predicts the parity of the selected return value. Training role
labels come from Python's AST. Inference uses tokenization and numeric token
values, without AST role labels. Identifier names are normalized.

## Experiments

The first experiment trains on return statements and conditional expressions,
then tests on assignment using a conditional expression. The second includes
both of those training styles and holds out assignments inside if/else blocks.
Some programs contain an unused numeric assignment. Each test has 1,024
generated programs. Three seeds are reported.

| Evaluation | Seeds 51 / 71 / 89, correct of 1,024 |
| --- | --- |
| Initial held-out behavior | 395 / 457 / 524 |
| Initial oracle roles | 1,024 / 1,024 / 1,024 |
| Expanded training, seen style | 1,024 / 1,024 / 1,024 |
| Expanded training, held-out branch | 797 / 916 / 1,024 |
| Distinct-position decoding, held-out branch | 897 / 901 / 1,024 |

Distinct-position decoding maximizes the sum of pointer logits subject to
four different numeric token positions. This is valid for these templates.
It can help or hurt behavior accuracy. The held-out exact pointer counts for
unconstrained decoding are 0 / 504 / 1,024 after expanded training.

## Limits

The grammar is small and generated. Training uses explicit role supervision,
and the evaluation shares the same numeric domain and comparison operator.
The classifier receives soft selections during ordinary inference, which can
occasionally give the correct label even when argmax pointers are incorrect.
Results do not demonstrate general code understanding or integration with the
shared AutoWriter. No prior checkpoint is used.

## Reproduce

From the repository root with CPU PyTorch installed, run

```bash
PYTHONPATH=src:. python -m experiments.structure_reader.run
PYTHONPATH=src:. python -m experiments.structure_reader.transfer
PYTHONPATH=src:. python -m pytest tests/test_structure_reader.py
```
