# Structure pointers with shared associative memory

This experiment connects the supervised structure reader to the existing
AutoWriter. Four soft numeric selections are written into the shared delta
memory with fixed role keys. For one-hot selections the update matches
AutoWriter.encode on the corresponding discrete pairs. A learned head reads
the resulting state and predicts the behavior label.

## Protocol

Each of three seeds pretrains the Core for 200 steps on local CPython
`ast.py` byte prediction. Two copies then train on the same generated
programs for 800 steps, with auxiliary byte loss weights 0 and 0.05.
The nonzero arm does extra computation. Both arms supervise role positions
using AST labels from generated programs. The held-out syntax assigns
values inside if/else blocks. Byte BPB is evaluated on 1,024 windows from
local `csv.py` before and after adaptation.

The experiment uses fresh initialization and its own pretraining, rather
than an existing project checkpoint. Byte BPB measures one previous task.
It does not measure retention of graph reasoning or general code ability.
The local Python version affects source files and results.

## Reproduction

From the repository root with CPU PyTorch installed, run

```bash
PYTHONPATH=src:. python -m experiments.structure_memory.run
PYTHONPATH=src:. python -m pytest tests/test_structure_memory.py
```

Results for all seeds and settings are in `results.json`.
