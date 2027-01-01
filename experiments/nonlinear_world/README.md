# 10/12/17 — hidden nonlinear transition and counterfactual probe

Base mainm ff3e725ad9c1e2cedd546437ec5cd68c48e27c04.
Raw four-bit states with one binary next-state outcome. Rules are XOR/AND/OR
of two hidden coordinates; train only pairs involving coordinate 0. Holdout
pairs exclude coordinate 0; triple parity is entirely outside the training
operator/arity family. A transition is inferred from the ten observed records,
without rule ID, and queried at a withheld state. The first four records can
come from a separately sampled rule (which can occasionally equal the current
rule); final six are generated with the current rule. The temporal boundary
is a supplied protocol, **not** learned switch detection. Training mixes
stationary and potentially switched episodes 50/50. No query label in inputs.

Two random-init models: flat 54→32→1 MLP (1,793 parameters) and shared
record/query encoder 9→40 followed by temporal mean pools, 84→16→1
(1,777 parameters). Both use full raw state, observations, same episode
samples, 64 per update, 1,000 Adam updates across five seeds per arm.
10,000 parameter updates for one complete matched study. The actual
implementation preserves all ten observed records, has no persistent
world model or general symbolic operator discovery. Parameter budgets
close, computational costs not matched. Analytic same-information
controls enumerate known train-only rule set or broader 22-candidate
catalog (all coordinate pairs and triple parity); posterior predictive
frequency under compatible candidates, .5 for empty support. Broad
catalog explicitly contains held families. Recent-label mean is a
weak baseline. Analytic baseline reads the six current records, same
timeline boundary; neural predictors also see the preceding four.

## Reproduce (CPU only)

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python experiments/nonlinear_world/run.py
    PYTHONPATH=src python -m pytest tests/test_nonlinear_world.py -q

Saved raw per-seed results, seed-13 weights and counterfactual counts.
Read NPZ arrays by model arm, index in weights then biases order.
Each eval condition has 2,048 held episode seeds per model/seed;
five seeds aggregate 10,240 each; stationary and switching are paired
draws, not independent sample counts. Counterfactual panel uses a
separate seed, excludes both one-bit-neighbor queries from all
support, and scores both predictions correct (also separately if
the rule output changes).

| Regime | flat % | shared relational % | broad analytic % |
|--|--:|--:|--:|
| Seen stationary | 70.78 | 75.72 | 92.02 |
| Seen switching | 70.38 | 73.91 | 92.02 |
| Held pair stationary | 59.69 | 62.16 | 92.00 |
| Held pair switching | 58.55 | 61.00 | 92.00 |
| Held triple stationary | 44.20 | 43.51 | 97.09 |
| Held triple switching | 44.90 | 44.25 | 97.09 |

Both correct on held-pair counterfactual: 32.97→37.74%, analytic 86.67%.
When one-bit intervention changes correct output: 12.30→17.92%,
analytic 85.93%. On held-triple pair accuracy is 16.06→16.50%, analytic
95.23%; changed-output pair accuracy 11.59→12.45%, analytic 94.73%.
Four unit tests passed. Shared encoder gains on held variable pairs
are limited; not stronger than analytic baseline or generalized
three-variable operator. No default promotion. This is an isolated
input-to-output transition prediction probe, not causal graph recovery,
planning, semantic understanding, or integration with existing Core;
its interface takes raw records and query for a future Core-compatible
candidate. The counterfactual check evaluates sensitivity on synthetic
known rules, not causal identification in arbitrary environments.
