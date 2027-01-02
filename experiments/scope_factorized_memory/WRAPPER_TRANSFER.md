# Targeted lexical-event transfer: return-call ambiguity

The unaugmented factorized model abstained on all shadow-family cases,
because it classified the unseen wrapper's `return function()` as query
operands. This experiment does **not** train on shadow assignments or any
held family fixtures. It replaces half of the *same* sibling/dispatch
training quadruples with a semantically unchanged extra outer wrapper
that returns the original function call; all four variants in a given
quad receive the same augmentation. Generated restricted CPython execution
verifies every augmented answer. The original role labels identify only
the actual subtraction query, so the extra return-call is negative
training evidence. No changes to architecture, weights initialization,
loss, supplied lexical segmentation or fixed scope transition.

Each of seeds1823 and1831 trains from scratch with 240 AdamW updates,
24,848 parameters, same 3,840 prompt presentations and identical ordered
sample indices as the original run (additional 480 actual updates,
7,680 presentations, 2 NPZ). This does **not** match byte-level computation:
wrapping adds input bytes and lexical runs.

| Seed | Original bytes | Augmented bytes | Original lexical runs | Augmented lexical runs |
|---|---:|---:|---:|---:|
|1823|1,145,513|1,324,473|260,790|281,294|
|1831|1,142,347|1,328,163|261,450|282,724|

The 800 wrapped sources per seed derive from the same initial 1,600-source
pool. Exact results from each unchanged held panel and fixed arithmetic
readout:

| Family | Original exact / strict (2 seeds) | Wrapped exact / strict (2 seeds) |
|---|---:|---:|
|siblings|576/576;144/144|576/576;144/144|
|dispatch|576/576;144/144|576/576;144/144|
|deep|576/576;144/144|576/576;144/144|
|shadow (unseen duplicate lexical assignments)|0/576;0/144|576/576;144/144|
|pass insertion format stress|412/768;103/192|768/768;192/192|

The 3,072 model prompt evaluations through the frozen learned decimal cell
all return exact answers under the supplied restricted scope law. The
comparison demonstrates improved **supervised lexical role extraction**
under a targeted format augmentation. It does not show autonomous scope
discovery: generic segmentation, supervisory role labels, exact known
grammar semantics for scope updates, selected decimal task and output
adapter still supplied. Strong hand-coded called-declaration baseline
already solves the original panel. The change is exploratory after
diagnosing the original shadow failures; a truly unseen broad program
distribution and joint real-language evaluation remain necessary.

Reproduce:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_factorized_memory.wrapper_transfer
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_factorized_memory.wrapper_replay
PYTHONPATH=src:. python -m pytest tests/test_scope_wrapper_transfer.py
```

Raw prompt output records archived under wrapper_evidence.json.gz;
summary/evidence hashes and weight SHA256 are in wrapper_results.json.
No extra optimization steps during replay. One targeted wrapper test
passed; local Ruff clean. Together the two related studies use 960 actual
optimizer updates and four trained NPZ files. No promotion to default
architecture.
