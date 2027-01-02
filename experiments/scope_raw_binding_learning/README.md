# Raw-byte lexical scope routing into the learned decimal cell

This experiment directly joins the frozen scope-sensitive causal panel and
the previously validated decimal transducer. It is a candidate **learned
binding** component, not an autonomous Python executor.

## Controlled training and eval

Two data/initialization seeds 17441, 17449; 400 sibling-family quadruples
(1,600 unique raw programs) per seed, distinct from held generation seeds.
Each arm begins random, same initialization per seed, trains 320 AdamW
updates in a fixed sequence of 16-source batches, i.e. 5,120 exposures
per model. Four models, 30,468 trainable parameters each, 1,280 actual
updates, 20,480 exposures. The source data and batch schedule are SHA256
bound in each result. The same training family appears in the held
siblings panel, but dispatch, deep, and shadow are completely unseen
template families. Training does not use their data or labels.

Only **offline training** sees CPython-generated ordered operand values and
their unique literal byte span labels. Model raw input is the entire source
byte sequence, padded in a batch, with local convolution, deterministic
sinusoidal positions and two attention blocks. Four learned endpoint heads
predict start/end for each of the two ordered operands. No tokenization,
parser, identifier comparison, known role, scope mask, answer token, true
target length or provided operand is used by the neural router during
inference. Valid spans must consist of canonical ASCII digits; malformed
span predictions abstain. The two predicted values, if valid, become the
flat input of the frozen learned 4,004-parameter subtraction cell
(seed 1583 anchored recurrent). The arithmetic operation, ordered span
head design and decimal convention are external priors. No candidate
receives a correct operand or output at inference; the frozen cell is not
updated. Complete generation has a fixed 16-byte cap and newline stop.

Equal-parameter baseline: attention queries/keys are calculated using only
positions, with values and residual stream still containing raw byte
features. Candidate: queries/keys computed from contextual content.
All other parameters, data and update counts match. This is a scoped
attention ablation, not a claim of superiority to other possible models.

Held benchmark: fixed `experiments/scope_acceptance/fixtures.py` panel,
3 independent generation seeds, 72 selected strict noncopy quadruples per
family (1,152 unique raw sources in total). The four input variants have
identical byte multisets. Scope declarations swap, nuisance literal values
swap, both swap, or no intervention. Exact operands, exact complete free
signed output, and strict all-four answers scored separately. Every model
sees all 1,152 sources; 4,608 model-arm calls, not 4,608 independent sources.
The inherited oracle and grammar-specific called-declaration rule each
score 1,152/1,152, not learned end-to-end baselines. Latest-name and
outer-first rules score 0/1,152 in this deliberately selected panel.

## Results

| Family (576 prompts per arm, pooled two seeds) | position-only exact output | content-attention exact output |
|---|---:|---:|
| siblings, seen structural family | 69 | 48 |
| dispatch, held family | 17 | 5 |
| deep, held family | 0 | 0 |
| shadow, held family | 2 | 0 |
| total (2,304 per arm) | 88 | 53 |

Exact ordered operand pairs: 86/2,304 versus 53/2,304; two baseline
shadow outputs were correct despite wrong operand pairs, so final answer
alone would overstate binding. Both arms fail all 576 strict quadruple
evaluations and all causal pairs. Valid predicted spans increased from
1,123 to 1,252 but exact pairs and causal sensitivity decreased.
Causal output change occurs only 23 versus 10 times of 1,152 comparisons,
including mistaken changes; nuisance-unchanged includes blank responses
and must not be interpreted as learned invariance. Across widths 2/3/4/12
the exact baseline totals were 36/16/9/27, content arm 22/9/10/12,
respectively. Neither learned model can replace the parser or exact
called-function routing control. No promotion.

Boundary: only two initialization/data seeds, generated controlled
programs, explicit training operand span labels and fixed operation. The
scope-sensitive acceptance targets are known to the evaluator but never
supplied to neural inference. No claim about general raw-language
understanding, mathematical autonomy, improved long-context efficiency,
or positive transfer. The next useful distinction is learned source
chunking, call-site and nonlocal event relation discovery, causal routing
among shadowed bindings, and independent templates/grammar, not simply
larger dense attention or recency optimization.

## Weight replay and same-world renaming stress

All four saved checkpoints were independently reloaded, SHA256 checked, and
all 4,608 primary held output records reproduced exactly. Additional
deterministic uppercase renaming of a subset of the held worlds (every
non-keyword identifier, not answers), verified with offline CPython:
24 quadruples per family for siblings and deep, 192 raw inputs per model,
768 total model-arm calls. The derived worlds are not additional independent
environments. Position-only and content-attention models get 14/384 and
10/384 exact operand/output pairs, respectively; both strict0/96 each.
All deep-family predictions fail again. This tests an identifier alphabet
not encountered in training (Python keywords remain lowercase).

Two regression tests passed: matched parameter counts, correct masked
padding/invariance, offline label span decoding and invalid span rejection.
Ruff passes. Reproducibility:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_raw_binding_learning.run --seed 17441
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_raw_binding_learning.run --seed 17449
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_raw_binding_learning.replay
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_raw_binding_learning.rename_audit
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest tests/test_scope_raw_binding_learning.py
```
