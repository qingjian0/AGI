# Episode-induced reusable state operators

This controlled experiment asks whether an explicitly compositional state representation
helps a neural model induce the **transition itself**, rather than rank a completed
answer. Each episode exposes five distinct input/output observations for each of
three anonymously indexed operations. The model sees only these observations, the
starting symbol and the ordered operation slots. The target is only the final symbol.
It receives no coefficients, intermediate-state supervision, or hidden answer at
inference.

A learned embedding and shared pair encoder produce an episode-local operation
context. The same learned network emits an 11×11 matrix per operation.

- **Kernel:** apply row-wise softmax, then propagate the state distribution by
  multiplying the selected transition matrix at every step.
- **Dense control:** use the identical parameterization and data, but propagate
  a dense tanh recurrent state instead, with final categorical prediction.
- **Analytic comparator:** infer an affine rule directly from two observations,
  check consistency on all five, and abstain if they contradict that family.
  This comparator knows the affine family; it is a stronger task-specific baseline,
  not evidence of autonomous structure discovery.

The categorical candidate is a potential state-transition core under a shared raw
sequence encoder/decoder. It does not yet replace or share weights with
`UnifiedSequence`. State IDs, observation boundaries, operation slots, chain order,
and a finite alphabet are provided by the task. No semantic/AGI promotion follows.

Training coefficients are drawn from 8 of the 10 nonzero slopes modulo 11,
all offsets, with held slopes 7 and 9. The nonlinear panel substitutes a cubic
permutation before each affine map. Train demonstrations' support-key bitmasks
are nonzero modulo 5; all test demonstration masks are zero modulo 5. This creates
strict support-set separation. Training depths are 1–3; test depths include 4, 8
and 16. Each test episode has two distinct starting values absent from demonstrations
for the first operation. All target pairs differ by construction; the strict
pair score requires both predictions correct. The narrower no-lookup subset
checks that **every** true intermediate argument was absent from the corresponding
operation's support; its count decreases with depth, so long-depth results are
not claimed as all-noncopy. Output symbol labels are finite and may appear in
the observed examples.

Both variants use identical model initialization seed, generated data stream,
training exposures, AdamW budget, and held panels (hashes in results.json).
The stochastic and dense recurrences do not have identical FLOP counts, and the
analytic comparator is not a matched neural architecture. All CPU, no paid compute.

Reproduce from repository root:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.learned_state_operator.run
PYTHONPATH=src:. python -m pytest tests/test_learned_state_operator.py
```

## Actual outcome

Two paired seeds, four checkpoints, 900 updates per checkpoint:
3,600 optimizer updates / 230,400 sampled training episodes overall,
42,305 trainable parameters per arm. Fifteen held panels × 512 queries per seed
give 15,360 scored queries per mode (30,720 across all four models).
Training loss on the last 30 updates is 2.3041/2.2934 dense and
2.3795/2.3777 kernel (seeds 601/607), near the uniform baseline ln(11)=2.3979.

Aggregated across both seeds:

| Panel | Dense correct /1024 | Kernel correct /1024 | Analytic correct /1024 |
|---|---:|---:|---:|
| Seen affine, depth 1, no lookup | 171 | 165 | 1024 |
| Held affine slope, depth 1, no lookup | 129 | 129 | 1024 |
| Seen affine, depth 4 | 108 | 88 | 1024 |
| Held affine slope, depth 4 | 97 | 91 | 1024 |
| Seen affine, depth 16 | 115 | 112 | 1024 |
| Held affine slope, depth 16 | 90 | 104 | 1024 |
| Nonlinear, depth 1 | 184 | 165 | 0 (abstain all) |

In the strict seen/held affine depth-4 pairs the dense model got 1/512 and
1/512 pairs correct; the kernel got 0/512 in both panels. Thus no support for
promotion: neither model learns reusable operators adequately.

## Root-cause probe: contraction of distinguishability

For a row-stochastic matrix K, define the Dobrushin coefficient
d(K)=max_{i,j} ||K_i-K_j||_1/2. For any distributions u,v, their total-variation
distance after the transition is bounded by d(K) times the previous distance.
For a chain of such matrices, the bound is the product of coefficients.
We directly measured that bound and the actual distance between paired
counterfactual state distributions in 2,560 fresh known-affine worlds.

The two trained models exhibit mean one-step coefficients about 0.185–0.188.
Mean actual TV distance at depth 1 was 0.1220 / 0.1232; at depth 4 it was
3.649e-5 / 3.380e-5; at depth 8 it was 4.20e-8 / 4.25e-8 (near FP32 floor).
The true environments are bijections, so their exact kernels would preserve
TV distance 1 throughout. Instead, the learned kernels nearly erase distinctions
between starting states, despite normalization and compositional execution.
This is an observed failure mechanism of this candidate, not a proof that all
learned stochastic state operators fail. It motivates testing information
preservation and transition induction with independent non-bijective controls,
rather than merely increasing recurrence depth or adding output ranking losses.

Run the diagnostic after training:

```bash
PYTHONPATH=src:. python -m experiments.learned_state_operator.diagnostic
```
