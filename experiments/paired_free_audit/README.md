# Paired free noncopy acceptance

The reusable `agi_ai.free_acceptance` evaluator passes only prompts, a fixed
byte budget and stopping byte to the prediction interface. It validates prompt
uniqueness, changed answers within each pair, output limits and identical
prompt/answer manifests before comparing arms. It records strict pair success,
an exact paired McNemar comparison, Wilson intervals and novel output bytes.
The interface cannot prevent a deliberately dishonest predictor from reading
a label through another channel; that must be checked in the caller. Wilson
intervals are descriptive; within-family pairs need not be independent.

This frozen audit deliberately samples **noncopy** cases: every expected
answer contains at least one byte absent from the entire visible prompt
(including document sentence and two demonstrations). 48 actual CPython
calls, four families, six counterfactual pairs per family, same call-byte
multisets and opposite outputs. Inputs/demos disjoint within the panel.
These are fresh generated calls, not an assertion that every family is
entirely unseen by every historical model. Answer labels come from actual
allowlisted Python functions, offline. No training or tuning occurred.
Frozen delta32 and copy31 checkpoint, same fixed 24-byte budget, greedy
incremental generation; no expected length or answer passed to models.

| Method | Exact /48 | Strict pairs /24 | Stopped /48 | Novel aligned byte /93 |
|---|---:|---:|---:|---:|
| nearest demonstration | 0 | 0 | 48 | 0 |
| generic edit projection | 0 | 0 | 48 | 0 |
| delta32 | 0 | 0 | 28 | 0 |
| copy31 | 0 | 0 | 30 | 0 |

A direct CPython function invocation gives the reference by construction;
it is not a neural candidate. This deliberately difficult selection is not
a representative sample of all Python tasks. No positive semantic promotion.
At 0/24 strict pairs the Wilson upper bound is about 13.8%, so we cannot say
the true rate is mathematically zero. No superiority over the edit reference
on this panel (paired exact p=1).

Reproduce:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src:. python -m experiments.paired_free_audit.run
PYTHONPATH=src:. python -m pytest tests/test_free_acceptance.py
```
