# Continual acquisition by conditional answer consistency

The preceding long-run native byte model improves held code compression but fails
free arithmetic composition. This experiment tests whether physically equivalent
observations of one new operation can supervise reusable computation without a
hard-coded operation in the model. It starts from
`experiments/longer_real_training/809_constant.npz` (not an independent
from-scratch replication or an external model).

For each real CPython gcd/lcm call, the training data presents both operand orders.
Each group also presents a counterfactual with the first operand's first two
digits interchanged, yielding a different answer while preserving prompt-byte
multisets. Every answer has at least one decimal digit absent from its own prompt.
Ground truth comes from the actual standard-library math functions. The model
receives raw bytes; no operands, operation roles, intermediate calculations,
or answer length are given to inference. Training uses teacher-forced answers.
The commutativity grouping is explicitly provided by dataset construction,
not discovered autonomously.

Compare equal model/data/optimizer arms with zero or 0.5 weight on the
symmetrized KL between next-byte distributions at aligned answer positions in
equivalent swapped calls. Both arms actually calculate this extra term; only
the coefficient differs. Four old tasks are jointly trained with the same
exposures in both arms. This is neither gradient projection, static replay
selection, nor output ranking; the proposed constraint is conditional
distribution invariance on newly acquired knowledge.

Two independent **data** seeds, common inherited weights, 100 AdamW updates per
arm, eight new examples per update. Three held panels have 48 calls each:
same-scale operands, longer operands, and longer operands with changed spaces.
Prompt disjointness from newly selected training is checked. All four answers
in each group must be independently correct for the strict metric, so constant
outputs cannot pass. Free generation uses only prompt and generated history
with fixed 14-byte cap and newline stopping, not target length. Swap agreement
alone can reward constant wrong outputs. Held code uses the inherited
32-gram-screened textwrap panel; old numeric scores use original held
seed-333 panels, not the full prior numeric corpus. Old auxiliary greedy
scores use their existing constrained-length protocol, not true free output.

Run on free CPU:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.continual_execution.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.continual_execution.baselines
PYTHONPATH=src:. python -m pytest tests/test_continual_execution.py
```

The nearest-observed baseline has parsed numeric operands and operation label,
hence is a stronger information-access comparator, not an equivalent native
architecture. The explicit interpreter is an oracle ceiling. The experiment
does not show discovery of commutativity, independent unseen operation
generalization, general language understanding, or AGI.

## Actual results (CPU, 400 updates)

| Panel | Warm exact (each seed) | NLL exact, pooled | Consistency exact, pooled | Swap equality NLL → consistency |
|---|---:|---:|---:|---:|
| Same scale | 0/48 | 4/96 | 4/96 | 14/48 → 19/48 |
| Longer | 0/48 | 2/96 | 2/96 | 20/48 → 22/48 |
| Longer + altered spacing | 0/48 | 0/96 | 0/96 | 9/48 → 14/48 |

The two pooled panels each repeat the same held prompts under different
training data seeds; these are not independent held-world counts. Strict
all-four exact is zero in every arm on every panel. Nearest parsed references:
same 4/96, long 6/96, changed format 2/96. Interpreter 96/96 on each.
The new objective narrows the last logged training symmetric KL, for seeds
1161/1171 respectively 0.01587→0.00973 and 0.01246→0.00891 nats, but does not
improve true free execution. Swap agreement can be achieved by consistent
errors. Old numeric free exact is warm 3/120, NLL 8/120 and 5/120, consistency
8/120 and 7/120 (same held data, different training exposures). Independent
held code BPB warm 3.51338, NLL 3.51689/3.48944, consistency
3.51617/3.48926. No consistent reduction of old-task error is established.

Four 29,442-parameter checkpoint files, 3,200 new supervised examples, 14,120
new target bytes, 204,800 old-code target bytes, 800 target bytes per old
auxiliary task. Exposure SHA exactly matches within each paired seed.
The train/hold canonical unordered operands are disjoint, and long vs
format panels have no canonical overlap (verified by baselines.py).
The shared weights are warm-started; the two data seeds do not establish
initialization robustness. No promotion. The next direction should examine
actual state calculation against operational observations, rather than adding
more invariance to a wrong output distribution.
