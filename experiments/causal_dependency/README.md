# Does the learned state distinguish causal from irrelevant changes?

Earlier native byte models failed free execution despite some improvements in
intermediate labels, loss and retrieval. We independently distinguish
sensitivity to meaningful evidence from sensitivity to a byte change.
The opt-in `agi_ai.causal_quad` evaluator requires four distinct byte-multiset
matched prompts, two genuinely different answers, and invariance only to
the nuisance intervention. Constant wrong outputs cannot pass.

Actual free CPU evaluation: three independent data seeds, two CPython
expression families (subtraction and square-plus-add), three panels (short
names, renamed, renamed with overwritten stale assignments), 16 quadruples
per seed/family/panel. 288 distinct quadruple instances (1,152 prompts),
three pre-existing frozen weights, 3,456 free query-setting evaluations.
No training or answer length at inference; fixed 16-byte cap and newline
stop. All inputs within one quadruple have exactly the same full byte
multiset; both causal targets require at least one decimal digit missing
from the entire prompt. Variable assignment position randomized. CPython
executes locally generated identifiers, integer assignments and expressions
with empty builtins to compute reference answers, never external code.
Reference interpreter is exact by construction; a copy-only baseline cannot
pass this noncopy selection. Not natural-language understanding or general
Python interpretation.

For a separate diagnostic at first distinguishing target byte, feed the
common target prefix (identical for both causal targets and excluded from
free generation). Compute total variation (TV) between relevant-swapped
and nuisance-swapped next-byte distributions, and directed change of the
correct-vs-alternative byte probability margin. No decoder training.

| Model, panel | Relevant TV | Nuisance TV | Directed margin change |
|---|---:|---:|---:|
| delta32 short | .04967 | .05739 | .00053 |
| delta32 renamed | .04067 | .04364 | .00032 |
| delta32 overwritten | .02756 | .02754 | .00012 |
| copy31 short | .03823 | .03102 | -.00010 |
| copy31 renamed | .03875 | .03603 | -.00001 |
| copy31 overwritten | .03157 | .03441 | -.00017 |
| long809 short | .01682 | .01312 | -.00061 |
| long809 renamed | .01120 | .01365 | .00069 |
| long809 overwritten | .01013 | .01277 | -.00075 |

All three models are **0/1152 exact and 0/288 strict quadruple**; TV changes
are not selective or reliably directed towards the correct output.
The longer-trained checkpoint has smaller response to both interventions;
do not conclude that greater invariance means better semantics. Teacher
prefix diagnostic is not proof of generation or reasoning. This is a
new causal-vs-nuisance evaluation on frozen models, not a candidate promotion.

Reproduce: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.causal_dependency.run`
with NumPy and torch. All raw prompts, generated outputs, exact reference
and diagnostic records plus weight hashes in results.json. Two pure-Python
evaluator tests pass. All generated data synthetic but evaluated by real
CPython. No external pretrained weights used.

Independent review re-executed all saved CPython references and recomputed
every score, confirmed 1,152 globally distinct prompts per model, missing
digits, intervention structure, and prompt-only capped generation. Training
corpus exact exclusion was not audited. The reviewer also identified an
impossible target-length protocol edge; the evaluator now rejects targets
longer than the fixed cap, with a third test. All actual targets fit.

## Secondary proximity audit (posthoc, no new weights)

`order_audit.py` groups the same 288 quadruples by whether the two current
relevant assignments are, on average, closer to the query than the two
nuisance assignments. This order was randomized at construction; the
diagnostic was chosen after the aggregate results, not preregistered.
99 near, 99 far and 90 ties per model. Mean relevant minus nuisance TV:

| Model | Relevant farther | Relevant nearer | Tie |
|---|---:|---:|---:|
| delta32 | -.01905 | +.01296 | -.00466 |
| copy31 | -.00278 | +.00651 | +.00346 |
| long809 | -.00459 | +.00341 | -.00017 |

All three flip sign between far and near. Delta32 has larger relevant TV
in only 30/99 farther cases versus 64/99 nearer cases. Directional margins
remain near zero, so a plausible limitation is proximity bias rather than
stable semantic dependency. These are descriptive same-data strata, not
independent confirmation or a causal estimate of model internals.
Reproduce: `python -m experiments.causal_dependency.order_audit`.
