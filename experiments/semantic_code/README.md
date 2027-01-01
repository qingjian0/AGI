# Raw-byte code behavior: branch semantics under template shift

Research 20/21/25. Reference qingjian0/AGI main 7e6f416; isolated optional
candidate, not replacement of Core or raw_numeric. Each of three random
seeds (13/29/47) generates 6,000 small Python programs. The program
chooses one of two assigned single-digit values depending on a comparison
(< or >) and branch value assignment, then returns parity. Offline target
is actual CPython execution, not the learner; the fixed, generated
source subset is checked by a narrow AST allowlist at label time. No AST,
tokens, candidate answers, executor, parser, or hand-built digit features
are supplied to either learned predictor. Only 96 raw byte positions
(including padding) enter its input.

Train templates: statement if/else and default assignment + conditional
overwrite. Unseen template: ternary conditional expression. Training names
are one-character a..h; held names entirely new two-character aa..hh.
Train/eval RNGs separate, exact program strings overlapping training removed
as pairs. Numeric pairs and structure families still recur; repeated
evaluation programs are possible, so counts are examples not fully independent
program families. Test pairs change one assigned operand independently of
the output, score both correct and subset where true output changes. All
panels use 512 original pairs per seed before overlap filter.

Ordered ByteBehavior uses learned embeddings, two shared convolution layers,
4-region pooling and MLP readout. Matched control sorts raw padded bytes to
remove order, then uses the exact same model parameter count and initialization.
Both 12,041 trainable parameters, same samples and Adam updates (600 × 64
per seed/arm), 3,600 updates total. Same-budget raw sorted ablation,
training-majority and a fixed raw digit parity shortcut (if first two
digits both odd, output 1, otherwise 0) are controls. That shortcut ignores
control flow and uses generator-specific placement; it is not a generic code
interpreter. The oracle interpreter is a separately identified exact upper
bound, not trained. No external weights.

## CPU test results (3 seeds pooled)

| Panel | n | Ordered | Sorted | Parity shortcut | Ordered both correct on changed pair | Sorted | Shortcut |
|---|---:|---:|---:|---:|---:|---:|---:|
| same family, exact strings held | 2406 | 76.23% | 74.77% | 74.19% | 49.76% | 49.11% | 51.53% |
| renamed | 3072 | 76.14% | 74.84% | 74.71% | 43.95% | 47.86% | 51.39% |
| unseen ternary | 3072 | 74.45% | 75.91% | 75.16% | 48.16% | 51.58% | 51.32% |
| joint template + names | 3072 | 74.54% | 75.42% | 75.16% | 43.42% | 50.13% | 51.32% |

Exact interpreter 100%. Majority about 50%. Ordered neural model does
not dominate sorted bytes or the simple digit shortcut under shift. Supply
of branch syntax and label family makes this a restricted diagnostic,
not general reasoning or actual real repository code semantics. Positive
same-family result can be explained largely by parity shortcut; **no
promotion**. Next research should redesign the benchmark so label cannot
be recovered by operand statistics and test structure-sensitive
counterfactual pairs at equal global byte multiset.

Run (CPU with train extra):
```
PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/semantic_code/run.py
PYTHONPATH=src python -m pytest tests/test_semantic_code.py
```

results.json includes raw per-seed count, hashes of training code and
weights_seed13.npz (ordered arm). validation.log is seed completion output.
No latency/GPU/autonomous language understanding claim.

An exact negative-control fixture switches the values selected by the true
and false branches while preserving the entire byte multiset. CPython
output flips. A sorted-byte model cannot distinguish these programs,
regardless of training. This fixture is a proof of that ablation's
information loss, not an evaluated population estimate.
