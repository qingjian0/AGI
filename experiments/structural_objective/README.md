# Shared observed-transition geometry, controlled ablation

This is an auxiliary objective for the **existing UnifiedSequence**, not a new
model or an external rule solver. The normalized recurrent+delta representation
at every actually observed byte is captured during training. For a transition
of width h=1 or h=2, define its displacement d(t,h)=z(t)-z(t-h). The transition
identity is the actually observed suffix of h bytes, not a future byte target,
task ID, semantic label, parser feature, or memory answer.

Positive pairs share that suffix but are from distinct batch rows. Each
positive has one sampled negative with a different suffix. The auxiliary
loss is the average of (1-cos(d_i,d_j)+max(0,cos(d_i,d_k)-0.1))/2 over pairs
and available horizons. It has no additional parameters, and inference is
unchanged. This is a deliberately limited hypothesis about **surface
transition invariance**; it may suppress the contextual role of identical
symbols, and cannot by itself establish semantic invariance. The cosine
contrast is also not a mathematical guarantee against collapse.

Training compares baseline NLL alone, NLL + 0.2 true geometry, and NLL + 0.2
geometry with observed suffix identity assignments rotated by a third of the
valid transitions. The last is a negative-control rather than an assurance
that every key assignment is unrelated (coincidental matches remain). All
arms use the same initialization, samples, updates and weights architecture.
Auxiliary arms do more compute, and shuffled control may yield a different
number of cross-row pairs; report the counts and timing.

Only free single-thread CPU is used; no pretrained weights. Prior source-separated
CPython byte windows, generated real-API Boolean calls and synthetic memory/
correction examples are used. Answer-supervised inputs are masked after the
last raw prompt byte during training, and the objective does not access the
teacher-forced answer. Independent source-and-call tests use different real
CPython functions, equal-byte-multiset pairs with changed outcomes, and
greedy output including newline. They are narrow behavior checks, not generic
natural-language understanding. Training has no access to these answers.

Reproduce from this repository root (requires the optional training dependencies):

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.structural_objective.run --steps 100 --seeds 251 257 263
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.structural_objective.diagnostic
PYTHONPATH=src pytest -q tests/test_structural_objective.py
```

Results record actual optimizer steps, loss curves, supervision bytes, pair
counts, data hashes and runtime. The three saved weight files are seed 251;
their held evaluations were exactly reproduced by loading into a fresh model.
The separate geometry diagnostic evaluates these checkpoints on 8 new held
batches per task, not the training batches. It reports both true and shuffled
label geometry. A lower auxiliary loss is **not** a demonstrated cognitive gain.

## Actual result (3 seeds, 9 arms, 900 AdamW updates)

Each arm/seed processed 76,800 sampled source-byte targets plus 800 targets
per each of the three other tasks. This is repeated sample exposure, not
unique source coverage. Each model has 29,409 neural parameters.

| Held metric (baseline / geometry / shuffled) | Baseline | True geometry | Shuffled |
|---|---:|---:|---:|
| Source-separated code mean BPB | 4.05995 | 4.06331 | 4.05957 |
| Generated API Boolean exact /192 | 83 | 87 | 85 |
| Synthetic memory exact /192 | 54 | 47 | 51 |
| Synthetic correction exact /192 | 43 | 43 | 43 |
| Independent source-and-call exact /144 | 0 | 0 | 0 |
| Independent both-correct answer ranking /72 pairs | 1 | 2 | 4 |
| Independent binary paired greedy exact /72 pairs | 3 | 2 | 1 |
| Mean arm training seconds | 6.93 | 8.89 | 8.46 |
| Total structural positive/negative pair groups | 0 | 203740 | 219056 |

True geometry slightly worsened code BPB in all three seeds. Its small
Boolean gain was not consistent by seed and cannot establish semantic
improvement; the stricter held source outcome remained 0/144, and memory
worsened. The held geometry diagnostic (one seed only) does show the targeted
latent structure changed: true observed-transition losses on code, Boolean,
memory and correction respectively were 0.2027/0.0857/0.2288/0.2228 without
auxiliary training versus 0.1876/0.0794/0.1799/0.1696 with true geometry.
Shuffled labels also improved some geometry values (0.1999/0.0841/0.1968/0.1860).
These are geometric losses, not ability measures.

**No promotion.** The actual experiments show that aligning repeated raw
surface transitions is insufficient for semantic understanding. Future
competition should ask whether learned context-conditional transformation
equivalence or counterfactual behavior invariance can improve behavior,
retention and code simultaneously; do not simply increase geometry weight.
