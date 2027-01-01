# Conditional coordinate recovery → learned raw span roles

This opt-in pipeline is an integration of the prior doubling discovery result
and RawNumeric's arithmetic and exact binding code. The lexer is replaced by
a context-conditioned 72-parameter span-role classifier (18 features × 4
supervised roles: write, read, value, structure). Digit alphabet membership,
alphabet of legal name bytes, whitespace and separators are supplied. In
particular the role classifier sees a previously unseen digit byte's
membership in the provided alphabet but never its numeric coordinate.
Names and digits can completely overlap. Unlike a static per-byte lexicon,
a shared learned classifier can assign the same span to different roles.
The explicit downstream grammar validates roles and calls the same
last-write binding and multi-digit Mapping arithmetic as RawNumeric.

## Protocol and evidence

CPU NumPy, three seeds 13, 29, 47, random from scratch, 200 labeled training
programs per seed, decimal digit symbols only, 240 updates per head and arm,
128 span samples per update. Full and contextless ablation are equal
parameters, supervision and update counts; 1,440 actual gradient updates
total. The exact supplied-grammar baseline has no training cost. During
evaluation the bridge recovers each permuted coordinate mapping from a
fresh noiseless addition oracle, with no mapping parameter supplied to the
bridge; known alphabet, family and carry semantics are nonetheless supplied.
Calibration(0,0) explicitly means assumed zero response corruption, not an
inferred guarantee. Per seed 4 independently generated regimes of 150
programs each, with reversed final operands sharing exactly the byte
multiset (1,800 pairs total, 3,600 program executions per arm):
decimal, unseen uppercase digit alphabet with long unseen names/dense
whitespace, overlapping name and digit alphabets, and new radix 5 with
overlapping domains. Long values sampled up to 10^14. All programs include
an overwritten name. 919 pairs have different arithmetic outputs.
No-context rejected all examples; full and exact baseline each got all
1,800 pairs and all 919 changed-result pairs correct. Learned full rejected
all 18 deliberately malformed programs across seeds. Structure/digit
alphabet overlap and uncalibrated mapping are explicitly rejected. Query
counts 19/15/15/9 by radix, within 2n−1. See results.json for per-seed counts.

## Limits

This is not learned arithmetic, autonomous syntax discovery, real-language
semantics, shared neural Core integration, or a stronger result than
the deterministic grammar baseline. It demonstrates conditional
lexical-context generalization under supplied separators/membership and
supervised labels, distinct from the preceding static byte lexicon.
The exact binding and arithmetic dominate the end-to-end test; the
strong baseline ties and is cheaper. Nothing is promoted. Hidden
separator ambiguity, unsupplied alphabet, novel grammar and operators,
noisy or out-of-family addition oracle remain unresolved. A lexical
collision with reserved structural bytes is rejected before observation
instead of inferred. No GPU or external pretrained model.

Reproduce from repo root with NumPy:

```
PYTHONPATH=src python experiments/numeric_bridge/run.py
PYTHONPATH=src pytest tests/test_numeric_bridge.py
```

The compressed NPZ files contain both heads' actual learned weights; no
external weights. Result counts and weights are from the executed run.
