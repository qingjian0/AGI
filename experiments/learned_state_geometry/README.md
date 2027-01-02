# Evidence-conditioned state geometry and deterministic path transport

This controlled continuation of `learned_state_operator` and `latent_law_induction` replaces a fixed expert bank with a kernel generated from unordered support pairs for each encountered relation. A 2-coordinate state in Z4 × Z4 has 16 possible positions. Each episode draws two unknown mappings with 2×2 affine coefficients+bias; evaluation also uses a cross-product term never shown in training. The model receives coordinate IDs, two groups of six observed transitions, a start, and a relation sequence. Hidden coefficients, family ID, intermediate trace and answer are absent from inference. Coordinates, operation grouping, step count and evidence boundaries remain supplied, not autonomously discovered.

The same 17,440 trainable parameters generate transition logits for each state. Three variants use identical initial weights and episode arrays per seed:

1. **joint**: normalize the full 16-state output and propagate distributions.
2. **factorized**: product of the two 4-state marginals obtained from the same joint logits, then propagate distributions (the input kernel may still depend on both coordinates).
3. **path**: the same factorized kernel, with hard intermediate argmax states and straight-through surrogate gradient; the final distribution remains soft. This can lose true hypotheses and produce exactly zero target likelihood when the erroneous path reaches an observed hard edge.

All variants override observed transitions by the exact supplied evidence. Neither has an advantage in labels, state budget, parameter count or update count. Endpoints alone supervise the training; no true trace used. This comparison does not claim identical arithmetic FLOPs.

Each of seeds 1511, 1523, 1531 and each variant uses fresh initialization, 360 AdamW steps, 48 episodes and two endpoint queries per update. Lengths 1–3 during training; test 1/4/8/16. Whole affine coefficient matrices satisfying a predeclared hash bucket AND noninvertible determinant mod 4 are held out; test supports use a disjoint key-mask bucket. Both initial queries are absent from the first operation's support. `cross` introduces an unseen bilinear term. Evaluation independently generates 256 paired episodes per seed × 12 panels, and tests all three recurrent modes on all saved weights. The strict metric counts pairs whose true endpoints differ and both model predictions are correct; mere many-to-one convergence cannot inflate it. The fully identified known-family comparator enumerates coordinate coefficient rows and rejects any operation whose full table remains ambiguous. It has stronger mathematical prior than the learned model and is not a fair information-identical neural comparison; it is an explicit ceiling with coverage, not a guarantee for open-set discovery.

Reproduce from repo root with training dependencies:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python experiments/learned_state_geometry/run.py
PYTHONPATH=src:. OMP_NUM_THREADS=1 python experiments/learned_state_geometry/audit.py
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest tests/test_learned_state_geometry.py
```

`results.json`: paired episode data digests, update count, losses and exact test counts including mode swaps. `audit.json`: all frozen weights reloaded, held test hash/counts checked, pair discrimination TV and high-confidence errors recorded. `*.npz`: all learned weights; `run.log` and `validation.log`: observed execution evidence. Do not promote this experiment to the default model on engineering validity alone.

## Actual result (CPU, 2027-01-02)

9 runs complete: 3,240 AdamW updates, 155,520 training episode exposures and 311,040 endpoint-label exposures. 9,216 held pair episodes across three independent data seeds (27,648 trained-weight evaluation pairs, not counting frozen mode swaps as independent worlds). Models all 17,440 parameters. Training data SHA and test SHA match across each seed's three arms. All nine weight files reproduce the stored primary/swapped correctness counts. Three focused tests passed; no promotion.

| Held panel | Joint soft correct | Factorized soft correct | Hard path correct | Known-family comparator correct/covered |
|---|---:|---:|---:|---:|
| Affine nonbijective, depth 1 | 248/1536 | 218/1536 | 237/1536 | 1474/1474 |
| Affine nonbijective, depth 4 | 626/1536 | 613/1536 | 350/1536 | 1432/1432 |
| Affine nonbijective, depth 16 | 672/1536 | 682/1536 | 377/1536 | 1414/1414 |
| Cross-product, depth 16 | 458/1536 | 454/1536 | 183/1536 | 442/442 |

For nonbijective depth 16, strict distinct endpoint pair correctness is **0/101 for every arm**; cross-product 16 is **0/173**. Thus marginally increased soft accuracy reflects convergence toward common endpoints, not two different starting states being computed correctly. Hard path has 340 wrong ≥0.9-confidence acceptances on nonbijective 16 (both soft modes zero), and 423 on cross 16 (both soft modes 2). On the same factorized weights, switching only inference from factorized soft to path drops 682→420 correct (and 0→286 wrong high-confidence acceptances); switching path-trained weights back to soft factorized improves 377→660 correct (340→0 high-confidence errors). Training alone is not the sole cause. This is a direct warning against deterministic path sharpening when the operator itself has not been learned: a hard exact observation can be correct as a local edge, yet highly confident and wrong globally when reached along a wrong inferred path. A useful next mechanism must preserve epistemic uncertainty across multiple coherent hypothetical operators and learn the unseen transitions, not just harden the current state.

Frozen audit confirms state collapse directly on the 101 held nonbijective distinct-output pairs at depth 16: mean total-variation distance between the two predicted distributions is 2.4215e-5 (joint), 7.8292e-6 (factorized), and 1.2410e-4 (path). Argmax endpoints are identical in 101, 101, and 100 pairs respectively. The hard path assigns exactly zero probability to 340 ground-truth endpoints, versus zero for both soft modes. Intermediate hardening does not repair lost distinction and produces unwarranted certainty.
