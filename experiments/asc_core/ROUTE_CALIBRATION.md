# Copy or generate a Python name

Run from experiments/asc_core on CPython 3.12.16 and torch 2.16.0+cpu.

    python calibrate_route.py > new-result.json
    python calibrate_route.py --replay

The first command refits. Replay loads route-calibration.json, checks both original
seed-0 model evaluations and recomputes every reported count. The two frozen
models were trained separately. Full context changes both the candidate set and
the scoring model. No default model or inference path is changed.

TEST (394) is now calibration data. Of 138 window examples where exactly one
expert was correct, only 9 favored generation. Fit 32 bootstrap logistic models
in parallel with ridge penalty including the intercept. Average their probabilities
and switch above 0.5 or 0.8. These are conditional scores on decisive examples,
not absolute probabilities of a correct answer. Input features include greedy
sequence confidence through EOS, candidate margins and name membership.
Joint adds greedy sequence log probability to the generation logit.
Missing means exact target absent from the candidate list, not substring absence.

| Strategy | FRESH /775 | EXTRA /649 | Total /1424 | Fixed vs copy | Broke vs copy |
|---|---:|---:|---:|---:|---:|
| Copy |384|312|696|0|0|
| Original |360|306|666|9|39|
| Joint |382|317|699|7|4|
| Calibrated |393|320|713|20|3|
| Conservative |385|312|697|1|0|
| Oracle |412|343|755|59|0|

Oracle uses labels and only bounds switching between these two predictions.
Calibrated changed 29 outputs. Six remained wrong. On 212 missing cases
it solved 13 of 37 recoverable by switching. On 1212 present cases it
rescued 7 and broke 3. Full-model transfer failed (783 vs 832 copy,
23 fixes and 72 regressions). Keep the gate experimental and specific to
the window checkpoint. Future tests should calibrate separately per checkpoint
and evaluate new modules across multiple base seeds. FRESH and EXTRA have
been examined in previous work. Bootstrap replicas share the same base model
and do not establish generalization to new projects or inference speed.
