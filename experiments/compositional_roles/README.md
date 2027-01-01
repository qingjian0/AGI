# Event-factorized lexical role learning versus format diversity

Prior role_generalization failed on unseen ternary syntax (22.20%) because branch roles
were reversed. This study uses the same lexical span IDs, exact identifier equality,
GRU contextualization and compare/parity readout as that experiment. The new
CompositionalRoles model shares pointer scores across 4 supplied event categories
(first assignment, second assignment, comparison, branch) and 3 supplied argument
categories. Nine role positions are supervised with offline AST labels; the role
head is factorized by adding event and argument scores. No AST is used for inference.

Protocol: seeds 13/29/47; each arm 1,200 unique balanced same-byte-multiset pairs
per seed; 180 batches of 16 pairs per arm, 9 role labels per program
(51,840 supervised role-location exposures per arm and seed); 1,620 total Adam
updates, CPU. Single format sees explicit if/else only; mixed sees explicit if/else,
default-then-if and ternary. Both use the same number of program pairs/updates/role
labels, not the same information: diverse syntax is additional prior information.
Mixed flat-role LexicalBinding is the independent architecture control. Parameter
counts are 14,313 factored vs 14,411 conventional; same width and optimizer, a 98
parameter difference, not exact FLOP matching.

Four independently generated panels, 128 paired cases/seed/panel, exact train
strings excluded across both arms: same-format short identifier, new long identifiers
with shared initial byte and known ternary, and two previously unseen syntax
variants wrapping the condition in parentheses (ternary and explicit if).
Parentheses change lexical sequences but do not constitute a new control-flow
operation family. All generated labels are CPython ground truth; no parser or
label is passed into the model at inference.

| Held panel | Single factored | Mixed conventional | Mixed factored |
|---|---:|---:|---:|
| Old if | 634/768 | 580/768 | 652/768 |
| New name, ordinary ternary | 389/768 | 580/768 | 658/768 |
| New name, wrapped ternary | 382/768 | 608/768 | 665/768 |
| New name, wrapped if | 634/768 | 615/768 | 684/768 |

For wrapped ternary, both members correct: 12/384 vs 290/384 vs 327/384.
Role position correctness on wrapped ternary: 3580/6912 vs 6912/6912 vs 6910/6912.
Thus exposing multiple forms substantially reduced extraction errors, but the
factored model's remaining gain versus the diverse flat-role model is an outcome
accuracy difference, not role extraction improvement. The improvement does not
prove a new operation is discovered autonomously. Explicit lexical tokenization,
exact identifier identity, the role taxonomy, two named assignments, comparison
and modulo-two output are limited grammar priors. No promotion to default Core.

Reproduce:
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.compositional_roles.run
PYTHONPATH=src python -m pytest tests/test_compositional_roles.py
```
The full per-seed results, log, and seed-13 mixed factored weight checkpoint
are included.
