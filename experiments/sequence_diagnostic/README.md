# Shared byte model: post-training gradient and read-path diagnostic

This is a frozen diagnostic of the three seed-151 checkpoints from
`experiments/unified_sequence`, not new training or a promotion result.
Recreate the exact 32 held examples for each of the four tasks using the
original per-task RNG. Reproduce intact BPB and correct-byte counts, then
compute one gradient vector per task on the held panel (mean cross entropy
over supervised positions). Cosines/norms are reported separately for each
shared parameter group and for all weights. There is no optimizer or update.

Ablations retain all weights and the same observed prompts: (1) zero the
output of the second context module while preserving the first GRU residual;
(2) for Delta only, zero the learned query vectors before the associative
read, preserving key/value writes and all other paths. These are inference
interventions which change downstream activation distributions, not
parameter-matched retrained controls. Check that random changes to future
input do not alter any outputs up through a fixed cutoff or the query point
for every checkpoint and ablation. All semantic/memory/correction answers
are exactly one byte, so the held target-byte exact score is a greedy score.
No case permits true future answer bytes in the context.

| Candidate | Language BPB | Semantics /32 | Memory /32 | Correction /32 |
|---|---:|---:|---:|---:|
| GRU joint intact | 4.0510 | 14 | 13 | 8 |
| GRU joint context off | 4.5673 | 15 | 11 | 1 |
| Delta joint intact | 4.0399 | 16 | 17 | 8 |
| Delta joint context off | 4.1572 | 16 | 16 | 6 |
| Delta joint queries zeroed | 4.0650 | 16 | 15 | 7 |
| Delta language-only intact | 3.4208 | 0 | 0 | 0 |
| Delta language-only context off | 3.7473 | 0 | 0 | 0 |
| Delta language-only queries zeroed | 3.5039 | 0 | 0 | 0 |

For the jointly trained Delta model, language/semantic cosine was +.0027
overall but -.1356 in the context module; semantic/memory was -.1216 overall,
-.1214 in the recurrent module and -.1513 in the decoder. Memory/correction
was +.3297 in the context but -.1486 in the shared decoder and +.0201 overall.
For the language-only checkpoint, memory/correction cosine was strongly
positive (+.9453 overall) despite zero correct answers; gradient alignment
alone is not evidence of successful positive transfer. These single
post-training held-panel observations do not estimate training-time gradient
conflict or generalize across seeds.

Delta read ablation worsened held memory BPB 2.2181→2.6447, exact 17→15/32,
language BPB 4.0399→4.0650. This shows measured read-path sensitivity, not
autonomous semantic memory. GRU context removal made correction 8→1,
while semantic accuracy stayed near chance. No default promotion.

Reproduce after the parent run:
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/sequence_diagnostic/run.py
```
