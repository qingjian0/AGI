# Real documentation/observed behavior matching

This is an independent semantic **diagnostic**, not an AGI capability claim.
It uses verbatim first paragraphs of 20 CPython docstrings, but the questions
and sampled arguments are generated. The operation names are omitted from
the question. Seven training families are from builtins.str and _operator;
three held families (math floor/ceil, gcd/lcm, posixpath basename/dirname)
are from independent sources. Actual trusted API calls determine outcomes.
The manifest records interpreter version and SHA-256 of each doc paragraph.

Each group fixes the arguments, observes the two differing operation
outcomes, and presents each outcome with both permutations of the descriptions.
The answer is one raw byte, 0 or 1. Same-outcome swapped prompts have identical
byte multisets. The strict four-way score requires both permutations for
both different outcomes. No candidate operation ID or output label is
available to the model. A constrained binary score is also reported; it is
not a substitute for free 256-byte decoding.

Training: 896 groups/3,584 distinct source-limited examples; 112 distinct
same-family holdout groups and 48 source-held groups. Each run samples 640
doc examples (80 AdamW steps, lr .001, batch 8), four arms total=320 updates.
Both paired data seeds use the same inherited 29,409-parameter delta_joint
checkpoint; these are not independent initialization replications. Joint
rehearsal adds 8 examples each of code, memory and correction per step;
the doc-only control gets identical doc examples but less total compute.
Two first-seed final weights are included; exact held-score reload verified.

| Arm/data seed | Seen-family free /448 | Source-held free /192 | Swapped pairs /96 | Four-way /48 | Old code BPB |
|---|---:|---:|---:|---:|---:|
| Inherited | 0 | 0 | 0 | 0 | 3.9133 |
| Doc-only/241 | 224 | 93 | 1 | 0 | 5.6853 |
| Joint/241 | 218 | 95 | 2 | 0 | 3.7856 |
| Doc-only/251 | 224 | 100 | 5 | 0 | 5.7079 |
| Joint/251 | 227 | 96 | 5 | 0 | 3.7961 |

The inherited model binary ranks were 94/192, with 1/96 swapped pair and
0/48 four-way. Fine-tuning mainly teaches the answer format, not robust
matching. A constant guess gets 96/192 and zero paired exact. A stronger
train-only bilinear surface ridge using hashed byte n-grams (1,056 features,
3,584 examples, fixed .5 regularization) scores 304/448 same-family and
88/192 held, 44/96 swapped exact and 5/48 four-way. It uses exact order
antisymmetry, explaining the paired difference. The neural candidate
does not beat this baseline on strict paired metrics. Joint rehearsal
preserves code notably better than doc-only but no general semantic or
cross-task transfer advantage is established. No promotion.

Reproduce from repository root after installing training dependencies:

```sh
OMP_NUM_THREADS=1 python -m experiments.semantic_corpus.run --steps 80
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.semantic_corpus.surface
python -m pytest tests/test_semantic_corpus.py
```

CPU only. Exact source hashes/metrics can differ with CPython releases.
