# Relational query representation

The prior reward-only policy frequently selected a fixed slot. This experiment
compares the raw-byte action logits with a tied similarity policy and a
uniform-query control, using the same inherited sequence checkpoint.

The tied policy extracts the goal and slot bytes at fixed offsets in the
documented 24-byte prompt, and scores their normalized shared embeddings
by dot product. A scalar controls the score scale. It receives no
correct-action labels or hidden values. Equality is a strong built-in prior:
the same byte has cosine similarity one. This is not autonomous discovery
of the prompt grammar or equality operation.

## Protocol

Two data seeds share the same pretrained initialization. Each arm uses
240 AdamW steps, 48 one-query episodes per step, and four code replay
windows of length 128 per step. The answer loss and REINFORCE reward
use only the selected observation. The uniform arm has no policy gradient.
Evaluation uses 384 sampled held-layout worlds and 384 novel-letter worlds per seed.
Counterfactuals change only the target value, holding the selected action
fixed. The copy reference returns the observed byte. Query selection is greedy
for raw and tied, and sampled for uniform.

The replay variant additionally trains on four examples each of the old
semantic, memory and correction tasks per step. It therefore uses more
training data and compute. Old-task evaluation is held-out teacher-forced
BPB and exact-match metrics from the existing evaluator.

## Results

On known held layouts, informative queries for seeds 461 / 467 were
99 / 90 of 384 for raw, 90 / 96 for uniform, and 384 / 384 for tied.
The tied policy already had 384 / 384 informative queries before training.
Novel-letter tied queries and answers were also 384 / 384 per seed.
The answer predictions match the observed-byte copy reference on these
panels. This is evidence for a useful explicit relational representation,
not for learned general planning.

The code-only replay arm substantially degrades old memory and correction
BPB. Additional old-task replay preserves these capabilities better while
retaining 384/384 informative queries on both panels for each seed.

| Held BPB, lower is better | Before | Code replay | Old-task replay |
|---|---|---|---|
| Memory, 461 | 2.718 | 5.971 | 2.307 |
| Memory, 467 | 2.611 | 6.562 | 2.571 |
| Correction, 461 | 2.928 | 5.982 | 2.524 |
| Correction, 467 | 2.844 | 5.685 | 2.531 |

Semantic BPB remains worse than before training in both seeds. In seed 467
it is also worse than code-only replay. See `results.json` and
`replay_results.json` for all measurements.

## Reproduction

From the repository root with CPU PyTorch and NumPy installed:

```bash
PYTHONPATH=src:. python -m experiments.relational_query.run
PYTHONPATH=src:. python -m experiments.relational_query.replay
PYTHONPATH=src:. python -m pytest tests/test_relational_query.py
```
