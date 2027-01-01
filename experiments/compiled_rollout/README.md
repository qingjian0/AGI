# Frozen hard graph decision compilation

The existing trained Core and IndexedCore expose an opt-in
`model.compile_rollout(state, kind)` API. No new trainable weights.
For fixed episode, weights and relation type, the hard model decision defines
a finite map (f) and stop flag (s). Compose jump maps by
(f_{2k}=f_k\circ f_k); retain the earliest stop in the two intervals.
Binary decomposition uses logarithmically many whole-table compositions.
This is not an acceleration of soft-state recurrence or arbitrary reasoning.
Batched floating-point evaluation may differ near exact ties; measured
decision parity is empirical, not a universal floating-point guarantee.

Reproduction (CPU, existing recorded trained checkpoints):
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/compiled_rollout/run.py
PYTHONPATH=src pytest tests/test_compiled_rollout.py
```

Three fresh graph seeds, two prior trained checkpoints and five horizons,
with and without learned stop: 60 conditions, all endpoint and stop outputs
matched the sequential decision table and cycle-aware reference;
48 conditions up to 1024 steps also compared directly against model loops.
The table holds 8 x 128 int64 decisions and bool flags (9,216 bytes).
Exclude model training, but include decision compilation in the direct
model speed comparison. For forced 1024 steps median end-to-end speedup
63.39x (delta) and 40.82x (indexed). At 16384 steps relative to sequential
table traversal, jump-only speed 239.20x and 159.64x, including build
53.01x and 20.69x. However, the stronger cycle-aware finite-state baseline
is **faster** than jump-only for all these single-query configurations.
Short one-step rollouts also lose to direct model evaluation. The direct
loop was not timed at 16384 steps. Thus no universal speedup or new
cognitive ability. The two model checkpoints have different underlying
graph accuracy, which this optimization deliberately does not change.
No default promotion; use only for immutable hard transition decisions,
and recompile after any episode or parameter update.
