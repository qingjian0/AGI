# Matched multiset program behavior

This follows `experiments/semantic_code`: the former task admitted a high-accuracy parity shortcut, which could defeat an order-sensitive model. Each new example is a *pair* of independently executable generated Python programs. The assignments have opposite parity; swapping the two selected branch values preserves every byte count and flips the CPython output. Condition orientation, comparison operator, assignment order and pair presentation are randomized. There are exactly as many zero as one labels. The train and test strings are disjoint; held panels separately test unseen two-character variable names, a new conditional expression template, and both. Randomization and exact deduplication are by generated string, not semantic family. The held names reuse characters in the train alphabet.

Both neural arms receive only raw padded byte IDs and use the exact same architecture and parameter count. One sorts the byte IDs, making every pair indistinguishable; that arm must score exactly 50% individual and 0% both-correct by any deterministic threshold classifier. The ordered arm uses a residual dilated 1D convolution stack, not a parser or an executor. CPython execution is used only to create labels offline in an allowlisted subset. Exact execution is the 100% analytic oracle for this synthetic problem, not a candidate model. Neither arm has shared Core training or a natural-language evaluation; the scope is a diagnostic for structural sensitivity. Position-specific shortcuts other than multiset/parity are not ruled out. No default promotion is implied even if the ordered arm beats the multiset lower-information comparator.

Reproduce: `PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/paired_semantics/run.py --steps 240 --seeds 13 29 47`.

## Observed CPU results

Three random initialization seeds, 16,801 parameters per arm, 240 optimizer updates per seed and arm (1,440 total), 3,000 distinct training pairs per seed, 24 pairs per update. Each test panel has 1,536 pairs across seeds; 6,144 pairs/12,288 individual programs across all four panels, identical for both arms. The seed-13 ordered checkpoint and raw counts are included. One dedicated test and Ruff passed.

| panel | ordered accuracy | multiset accuracy | ordered both correct | ordered ranking |
|---|---:|---:|---:|---:|
| same | 49.09% | 50% | 33.27% | 48.18% |
| renamed | 50.10% | 50% | 17.12% | 50.33% |
| new template | 48.63% | 50% | 15.04% | 49.02% |
| joint | 48.89% | 50% | 11.98% | 49.09% |

The multiset model gets exactly 0% both-correct on every panel as predicted; its within-pair logit differences are zero. The ordered candidate can change predictions when syntax changes, but it does not reliably associate these changes with the correct semantic outcome. Both-correct alone is insufficient: an answerer randomly choosing one of the pair as positive and the other as negative achieves 50% expected both-correct if pair membership is supplied (not the task's single-program inference contract). Independent random binary predictions yield 25% expected both-correct. Neither individual accuracy nor within-pair ranking shows an advantage. The order-sensitive model is rejected; the dataset is a more stringent diagnostic than the previous shortcut-rich task. The next useful test should introduce learned binding/conditional-state execution in the shared model rather than simply adding more convolution layers. These generated programs are not an independent real-software corpus.
