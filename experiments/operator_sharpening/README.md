# Frozen stochastic operator sharpening

Independent follow-up to the learned_state_operator failure. Reuse the
two trained kernel checkpoints, with **zero optimizer updates**. Compare
unaltered row softmax T=1 to a fixed, pre-evaluation exhaustive temperature
sweep (0.5, 0.2, 0.1, 0.05), row argmax, 20 log-Sinkhorn normalization
iterations at T=0.2 with final row normalization, and maximum-weight
bijective assignment on original logits. The latter deliberately adds a
known bijection constraint; it is not learned operator discovery and is
not an equal-compute inference arm. No settings were selected based on the
held scores. We report all settings, not just the best.

Independent data seeds 6301/6307, distinct from the training and original
held seeds, generate 256 pairs per panel across four families and depths
1/4/8/16. Total 8,192 worlds/16,384 queries scored per setting, 131,072
query-setting evaluations. Panels retain the original support-key split;
starts are absent from first-operation support, while per-hop no-lookup
counts are recorded. A new square-family many-to-one control uses the same
held support partition and random affine coefficients on x^2 mod 11.
Its counterfactual outputs can coincide, unlike the original three
bijective families; paired results therefore must not be conflated.
Since it preserves distinct pairs even when truth collapses them, hard
assignment is necessarily misspecified there.

## Results

Complete final-symbol accuracy, summed over both checkpoints and four
depths (each family denominator 4096):

| Setting | Seen affine | Held affine | Cubic | Square |
|---|---:|---:|---:|---:|
| T=1 | 426 | 378 | 444 | 223 |
| T=.5 | 425 | 378 | 448 | 226 |
| T=.2 | 420 | 386 | 436 | 235 |
| T=.1 | 423 | 375 | 430 | 225 |
| T=.05 | 419 | 387 | 442 | 237 |
| Row argmax | 426 | 384 | 442 | 239 |
| Sinkhorn | 335 | 344 | 370 | 375 |
| Assignment | 364 | 347 | 380 | 403 |
| Affine analytic comparator | 4096 | 4096 | 0 (abstain) | 0 (abstain) |
| True transition oracle | 4096 | 4096 | 4096 | 4096 |

At depth 16, seen affine T=1 gives 89/1024 correct, mean paired total
variation essentially 0; T=.05 gives 85/1024, TV=.005449; hard row argmax
85/1024, TV=.056641; assignment perfectly preserves TV=1 but gives only
84/1024 correct, 3/512 pairs. Held affine depth 16 T=1 gives 92/1024,
T=.05 111/1024, and assignment 86/1024, 3/512 pairs. No setting is reliably
accurate; preserving distinguishability does not identify the correct
operator. At depth 1, sharpening cannot change softmax argmax, while the
assignment constraint worsens seen affine accuracy 165 to 91/1024 and
held affine 115 to 62/1024. This independently supports the distinction
between contraction and wrong induced operators.

Square family depth 16 has 359/512 coincident true target pairs; forced
bijectivity makes matching both impossible for those cases. Across square
depths, assignment raises individual accuracy 223 to 403/4096 but reduces
paired correct 38 to 10/2048. This is not a genuine generally beneficial
correction. Results retain row entropy, column-mass error, TV and strict
per-hop no-lookup accuracy, plus affine-specific and true-transition
oracles. The latter is a ceiling by construction, not a competing
trainable model. No promotion.

Original experiment caveats remain: finite categorical symbols, explicit
operation slots, support boundaries and chain order, known support family,
final rather than transition supervision, and no raw byte integration.
The original diagnostic cannot conclude that eliminating contraction alone
will fix the model; this test explicitly falsifies that sufficiency on
these frozen checkpoints.

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.operator_sharpening.run
```
