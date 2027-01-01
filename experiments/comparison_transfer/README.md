# Comparison direction transfer

The experiment tests a shared-memory behavior reader on paired programs
that differ only in comparison direction at evaluation time. The input is
never equal to the threshold, and the two branch constants have opposite
parity. Thus the paired labels differ. Training uses return statements and
conditional expressions. Held-out programs use if/else assignments, new
identifier names and up to three unused numeric assignments.

The direction arm supplies the lexical presence of `<` and `>` to the
behavior head. The ablation zeros these two features. Both arms use learned
numeric pointers, supervised with generated AST role labels, and the shared
AutoWriter memory. The lexical feature is explicitly provided, so this does
not test discovery of comparison semantics from raw text alone.

The diagnostic experiment evaluates separate syntax and distractor shifts
and supplies oracle role positions to distinguish extraction from reasoning
failures. No prior checkpoint is used.

## Reproduce

From the repository root with CPU PyTorch installed, run

```bash
PYTHONPATH=src:. python -m experiments.comparison_transfer.run
PYTHONPATH=src:. python -m experiments.comparison_transfer.diagnose
PYTHONPATH=src:. python -m pytest tests/test_comparison_transfer.py
```

See `results.json` and `diagnostics.json` for per-seed counts.

## Matched compositional training

`matched.py` and `compose.py` both use 4,096 training pairs and 800
steps per seed. The compositional arm replaces half the original examples
with if/else returns and conditional-expression assignments. The held-out
form uses assignments inside if/else branches. The comparison operators and
numeric domain occur in training. This tests a narrow combination of syntax
forms, with explicit role supervision and a lexical direction feature.

| Seed | Original syntax | Compositional syntax |
| --- | --- | --- |
| 51 | 214 / 1,024 | 1,020 / 1,024 |
| 71 | 249 / 1,024 | 748 / 1,024 |
| 89 | 220 / 1,024 | 637 / 1,024 |

Oracle role inputs give at least 1,023 / 1,024 correct in the compositional
arm. Extraction remains seed-sensitive. These are generated examples, not
a general code benchmark. The earlier diagnostic also separates syntax
shift from distractor shift.

```bash
PYTHONPATH=src:. python -m experiments.comparison_transfer.matched
PYTHONPATH=src:. python -m experiments.comparison_transfer.compose
```
