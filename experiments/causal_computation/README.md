# Causal assignment subtraction: learned latent digit-transition computation

Previous unrestricted byte decoders produced zero free exact results on the
frozen noncopy causal quadruples. This experiment deliberately supplies a
**restricted, explicit input interface** to isolate whether computation itself
can be learned and reused at unseen lengths. It is not a solution to raw-byte
role inference, unknown-operator discovery, or general semantics.

## Mechanism

The fully consumed bounded parser handles simple positive decimal literal
assignments, most recent writes to identifiers, and a final `left-right => `
query. It never evaluates Python code, compares magnitudes, calculates the
answer, or receives the true output/prefix/length. All other grammar is
rejected. Names, digit segmentation, operation, and operand order are supplied
by this parser; nuisance invariance follows from it, not a learned mechanism.

A 4,004-parameter stochastic finite-state cell learns
`T[a,b,s,d,s_next]`, normalized over output digit and next latent state.
Starting from state 0, propagate the belief `h` via
`J[d,s_next] = sum_s h[s] T[a,b,s,d,s_next]`,
`p(d) = sum_s_next J[d,s_next]`, `h_next = sum_d J[d,s_next]`.
A learned 2x2 terminal sign readout maps final state probabilities to
sign probabilities. The same cell runs both operand orders, and the learned
sign selects the correct magnitude lane. Formatting reverses the predicted
LSD-first digits, strips predicted leading zeros and adds predicted sign/EOS.
Width is the larger observed operand width, never answer length.

Only width-2 operand pairs are trained. Targets are the final signed integer
and its two deterministic modulo-width digit re-encodings (forward/reverse),
not intermediate carry/borrow targets. No teacher forcing or true digit
prefixes. Explicit priors include digit coordinates, two latent states,
left-to-right state recurrence in LSD order, both operand orders, sign
selection and deterministic formatting. Terminal-anchored initialization
orients the *learnable* sign matrix to diagonal logits +1 and off-diagonal
-1; after initialization all parameters are learned. The unanchored alternative
uses random sign logits. No numeral subtraction table is initialized.

The matched control resets the latent belief at every digit, preserving
parameters, digit inputs, optimization steps, batch examples, order, target
information, and terminal initialization. It is not an equal-compute claim
against previously published neural byte models. The strong exact parser +
integer subtraction comparator is perfect on this grammar by construction.

## Actual CPU experiment

3 seeds (1583,1597,1601), 2 recurrence settings x 2 terminal initialization
settings x 600 AdamW updates = **7,200 actual updates / 12 NPZ checkpoints**.
Batch 128, learning rate .03, equal 4,004 trainable parameters, 921,600 pair
exposures, 1,843,200 forward/reverse lanes (not independent examples).
Training operand pairs exclude all held operand pairs including reversed
order, not local digit-pair combinations. No external model weights.

The frozen prior noncopy subtraction panels are re-created with their
original three environment seeds; 48 quadruples/panel, each with four prompt
variants, same-byte-multiset relevant and nuisance interventions. 576
unique prior prompts. Independently generated additional long panels contain
64 quadruples each, widths 3,6,12,32, renamed identifiers, changed assignment
spacing/order and stale overwrites, 1,024 unique new prompts. Long panels
are not constrained to noncopy digits. The reference is integer subtraction
in trusted CPython; only the generated assignment grammar is supported by
our parser. All free outputs are scored at a cap of 16 (prior panels) or 64
(long panels), with generated newline. Model-seed aggregates below repeat
identical 1,600 held inputs and 400 quadruples per model (not independent
4,800 prompts).

| Held panel | Reset exact/strict | Recurrent random init exact/strict | Recurrent anchored exact/strict |
|---|---:|---:|---:|
| Noncopy short (/576,/144) | 342 / 84 | 486 / 121 | 576 / 144 |
| Noncopy renamed (/576,/144) | 270 / 63 | 466 / 115 | 576 / 144 |
| Noncopy overwritten (/576,/144) | 306 / 72 | 474 / 117 | 576 / 144 |
| 3 digits (/768,/192) | 270 / 63 | 560 / 132 | 768 / 192 |
| 6 digits (/768,/192) | 24 / 6 | 516 / 129 | 768 / 192 |
| 12 digits (/768,/192) | 0 / 0 | 512 / 128 | 768 / 192 |
| 32 digits (/768,/192) | 0 / 0 | 512 / 128 | 768 / 192 |
| **All (/4800,/1200)** | **1212 / 288** | **3526 / 870** | **4800 / 1200** |

Both reset initializations produce the same held correctness counts. All
three anchored recurrent models scored every prompt and quadruple exactly;
unanchored recurrent seed 1597 failed sharply (326/1600 exact and 70/400
strict). This suggests terminal sign orientation matters for learning the
latent state semantics; optimization robustness is limited to these seeds.
The anchor was investigated after seeing the unanchored failure and is
therefore exploratory rather than pre-registered. Same-panel comparison is
not independent confirmation of the anchor's robustness.

Post-training diagnostic: all 200 local hard `(a,b,s)` transition choices
match exact decimal borrow semantics for each successful seed (both
states 100/100). The failed recurrent seed matches only 45/100 and 6/100.
This analytical check is not used in training or inference. A second
fixed-seed stress set of 420 examples, including unequal operand lengths,
zero, equal operands and long borrow cascades up to 64 digits, yields
420/420 for all three anchored recurrent checkpoints, 172/420 for every
reset, and 109/420 for failed unanchored recurrence. The five successful checkpoints (two unanchored and three anchored)
are repeated initializations of the same local mechanism.

All 12 weights reloaded and regenerated the full held panel results exactly,
including raw outputs. Three regression tests verify parser boundaries,
opt-in cell shape/gradients/parameter budget, and prompt-specific free output.
`initial.json` and `anchor.json` summarize actual separate runs;
`*_evidence.json.gz` contains full prompt, reference and output hex for every
case; `verify_evidence.json.gz` contains complete stress records. SHA256
of each evidence file and each NPZ are recorded. Training logs retained.

**Do not promote as end-to-end native cognition.** This proves that reusable
local arithmetic *can* be learned under a deliberately strong decimal and
terminal-state prior, not that the model discovers arithmetic or roles from
raw experience. Parser/perfect deterministic algorithm remains stronger in
cost/reliability; generalized variable binding and unknown syntax/operations
are unresolved. No real text/old task retention, GPU or AGI-wide gain measured.
The next useful integration isolates learned raw symbol binding and operation
selection before this opt-in cell, with oracle parser ablations and the same
strict noncopy protocol, rather than claiming all raw semantic failures fixed.

Reproduce from repository root:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.causal_computation.run --steps 600 --initial-only
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.causal_computation.run --steps 600 --anchor-only
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.causal_computation.verify
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 python -m pytest tests/test_causal_computation.py
```
