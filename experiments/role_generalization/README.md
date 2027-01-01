# Lexical span role generalization and branch-order failure

A restricted raw ASCII lexer groups contiguous letters, drops whitespace,
recognizes the supplied exact lexemes if/else/out, and preserves punctuation
and digit bytes. This is **a strong supplied lexical prior**, not autonomous
tokenization, and not a complete Python lexer. No AST, answer, assignment role,
or branch position is supplied to the inference model. Names are anonymized
in the recurrent role encoder; exact contiguous-span identity is a separate
input relation. Both arms use identical 14,411 parameters, lexical
canonicalization, bidirectional GRU, 9 learned pointer distributions,
comparison/parity heads and manually specified conditional mixture.
The matched control replaces exact span equality with first-byte equality,
retaining all other information and budgets. This is relation-information
ablation, not an improvement in learned equality.

Three seeds (13,29,47), 2,400 same-byte-multiset counterfactual pairs per
seed, two training templates, deliberately colliding two-character names
(aa,ab,ac,ba,bb,bc,ca,cb). Each arm trains 180 Adam updates, batch 32
programs (16 pairs), exactly 51,840 offline AST token-position labels and
5,760 behavior-label exposures per arm/seed. 1,080 actual updates in total.
Independent 256-pair panels/seed each: same names/templates, unseen long
names sharing first letter z, unseen ternary template, and both shifts.
Exact original program strings are excluded from held panels; role labels
never used as runtime inputs. Full names 4-5 chars at test. Seeds and
fixture hashes are in results.json. No independent natural-language data.

| Held panel | First-byte correct /1536 | Full-span correct /1536 |
|---|---:|---:|
| Same | 1201 | 1356 |
| Unseen long names | 768 | 1377 |
| Unseen ternary syntax | 436 | 330 |
| Joint | 768 | 341 |

Full-span unseen names: 1377/1536 = 89.65%, both correct 617/768 vs
0/768 for first-byte control. Both arms correctly identify all 13,824
roles for known grammar even with unseen names. But full model performs
worse than chance on unseen ternary grammar (341/1536 joint, 22.20%).
Per-role diagnostic seed13: 7/9 roles correct for every program;
true and false branch references consistently reversed. Manually swapping
the two predicted branch pointers (oracle knowledge of test grammar,
no added training) improves 5/512 to 507/512, which precisely localizes
the failure. This is not autonomous performance. The scheme relies on
supplied lexical identity and dense equality storage (40x40 FP32 matrix);
not an integrated Core, not an open-language model and not promoted.

Reproduce:
```
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.role_generalization.run
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.role_generalization.branch_diagnostic
PYTHONPATH=src python -m pytest tests/test_role_generalization.py
```
