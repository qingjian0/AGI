# Raw-byte learned role binding and conditional execution

## Question and design

The earlier paired_semantics experiment removed byte-count shortcuts; the
ordered encoder then scored approximately chance on unseen syntax and names.
Can explicit role extraction make conditional execution trainable? This
opt-in prototype retains the same closed-language generated fixtures, raw
96-byte input, same-multiset paired counterfactuals and offline CPython labels.
It uses a learned convolutional contextual encoder, nine positional role
heads, two associative assignment slots, and learnable compare/parity heads.
Cosine matching maps four reference slots to the two assignment slots; a
fixed conditional mixture combines true/false output distributions.
No AST, oracle, interpreter, role annotation, or target output is supplied
at ordinary inference. The restricted semantic structure and number of slots
are human-provided.

Both arms have 18,203 parameters and identical initialization, 3,000 train
pairs/seed, batch schedule (48 programs/update), 240 Adam updates, and final
behavior supervision. The supervised arm additionally receives nine AST
position targets (first character of assignment keys, values, condition
operands/operator, true/false references) per program. These give 103,680
additional role labels seen per seed; this is an explicit additional
supervision advantage, not equal-information learning. The ablation has
the exact same architecture but receives no extra role targets. Train and
test exclude exact string overlap; test fixtures have the same distributions
and seed offsets as paired_semantics. The permutation-based pair setup
guarantees distinct opposite labels for each same-multiset pair.

## Actual CPU results

Three initialization/data seeds, 1,440 updates total. Each panel includes 512
pairs/seed = 3,072 individual programs and 1,536 pairs across seeds.

| Panel | Behavior-only correct | AST-supervised correct | Both members correct (behavior-only / supervised) |
|---|---:|---:|---:|
| Same templates | 1723/3072 (56.09%) | 2955/3072 (96.19%) | 364/1536 / 1429/1536 |
| New two-character names | 1541/3072 (50.16%) | 1521/3072 (49.51%) | 120/1536 / 169/1536 |
| New ternary syntax | 1553/3072 (50.55%) | 981/3072 (31.93%) | 127/1536 / 287/1536 |
| Both shifts | 1500/3072 (48.83%) | 1539/3072 (50.10%) | 119/1536 / 135/1536 |

Role accuracy with supervision: 27648/27648 on same templates,
8695/27648 renamed, 20720/27648 new syntax, 6448/27648 joint. On the held
joint panel pair ranking is 749/1536 (48.76%), no improvement over chance.
The fixed slot structure is helpful only inside the supplied grammar;
the learned extractor fails to generalize roles to unseen syntax and name
length shifts. The first-character representation also cannot distinguish
arbitrary names sharing a first byte. It is not general variable binding.

A separate diagnostic restores only the true role positions (seed 13 saved
checkpoint; no additional training), resulting in 1004/1024 same, 1002/1024
renamed, 996/1024 new syntax and 1000/1024 joint, compared with ordinary
inference 1004, 508, 139, 525. This oracle substitution localizes the
major OOD failure to role extraction rather than conditional execution,
but is **not independent model performance**. No promotion to default
architecture or claim of autonomous discovery; this is a separate neural
prototype, not integrated into existing Core state.

## Reproduce

```shell
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.raw_binding.run --steps 240
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.raw_binding.oracle_diagnostic
PYTHONPATH=src python -m pytest tests/test_raw_binding.py
ruff check src/agi_ai/raw_binding.py tests/test_raw_binding.py experiments/raw_binding
```

Raw results, training log and one complete checkpoint are included. The
diagnostic validates the saved checkpoint's ordinary pathway and explicitly
separates provided-role execution from end-to-end performance.
