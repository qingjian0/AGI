# Outcome-only nesting and identity-message ablation

After supervised role pointers improved held parentheses but still relied on a supplied
role taxonomy, this experiment removes role labels and all parser/AST supervision.
Each program assigns two distinct opposite-parity digits, then evaluates a full
binary tree of conditional expressions. Conditions compare the two identifiers,
and each tree contains equal counts of both leaf identifiers. The paired example
flips all leaf identifiers, preserving the raw byte multiset while changing the
CPython behavior label. Only internally generated fixtures are executed.
Inference uses supplied ASCII lexical boundaries, reserved keywords and local
identifier ranks, not a grammar parser or external execution. The identity rank
already gives both arms identifier information.

The two matched 19,393-parameter models share token embeddings, bidirectional
GRU, second GRU and readout. The proposed arm averages contextual states over
equal identifier ranks before the second GRU; the control uses only self
connections (same tensor dimensions and trainable parameter count, but different
information path). No role annotations, parse trees, supplied operators or
ground-truth depths enter either model. The learned models are compared under
identical data, supervision, seeds and update counts. Ground-truth CPython
execution is an exact oracle on the generated fixtures, not a learned baseline.

CPU, three seeds 13/29/47, 800 independent paired train programs per seed,
depths 1 and 2, strict comparisons only, 180 batches of sixteen pairs per arm:
1,080 actual Adam updates total. Each seed has 128 pairs per held panel,
with distinct long identifier spellings and train/test strings disjoint.
Depth 3 has genuinely new nested length/structure. Held <=/>= adds an unseen
lexical operator combination, although because digits are unequal its semantics
coincide with </>, respectively; this cannot demonstrate new operator discovery.

| Held panel | Self-only correct/768 | Identity messages correct/768 | Both correct/384 (self / identity) |
|---|---:|---:|---:|
| Depth 1, renamed | 408 | 478 | 158 / 199 |
| Depth 2, renamed | 431 | 430 | 194 / 153 |
| Unseen depth 3 | 380 | 385 | 88 / 115 |
| Unseen <=/>= depth 2 | 399 | 409 | 164 / 96 |

The 70/768 gain on depth 1 is not retained on depth 2, and the depth-3
accuracy is effectively chance. Paired ranking on depth 3 is 192/384 vs
189/384, showing no ordering benefit. On unseen operators both-member accuracy
actually gets worse. This evidence falsifies the idea that explicit identifier
message flow alone yields autonomous nested execution. No promotion; a future
test needs mechanism-level composition, not merely more identity links.

Reproduce:
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.nested_raw_structure.run
PYTHONPATH=src python -m pytest tests/test_nested_raw_structure.py
```
Per-seed results, logs, and a seed-13 proposed checkpoint are included.
