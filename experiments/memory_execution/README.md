# Causal learned execution memory: adaptive query feedback

A shared raw-byte encoder, one causal recurrent representation and one
256-way decoder are used for all tasks. This is a candidate model, not the
formal default. At each position a causal memory contains the encoder states
of the observed prefix. Let (e_t) be the byte GRU state and start (h_0=e_t).
The three tied computation steps update

$$
r_j=\operatorname{Attention}(W_q h_j+b_j,W_k e_{\leq t},W_v e_{\leq t}),
\qquad h_{j+1}=\operatorname{GRUCell}(r_j,h_j).
$$

The fixed-query control substitutes (e_t) for (h_j) in the query only,
retaining exactly the same parameter shapes, number of reads, transition
updates, and inputs. Learned step embeddings (b_j) are present in both
arms, so the control need not repeat identical reads. Both arms use a
quadratic causal attention computation, not a bounded or compressed memory
claim. No operation ID, parser, intermediate execution trace, answer length,
candidate answer, oracle, or external model is provided at inference.

## Experiment

Two independently initialized seeds (509, 521), each with two matched arms
and 200 AdamW updates (800 actual updates), 32,640 trainable parameters per
arm, from scratch. 9,600 behavior-case exposures across all runs, 28,614
supervised final-answer bytes, 204,800 sampled CPython training-source byte
targets, plus 6,400 one-byte old-task targets. Each seed uses 360 distinct
training prompts. The held panels use 24 changed-output, same-byte-multiset
pairs per split. Every target contains at least one digit absent from the
entire input prompt; pure copying is provably insufficient. The held
prompts and exact training prompts are disjoint. The four panels are
seen composition (new prompts), withheld operation combinations, three-call
depth extrapolation, and held gcd/lcm APIs. Calls are generated in a
controlled grammar, and outcomes use actual trusted CPython numeric
operations offline. New APIs are not taught their semantics, so their
failure does not prove inability to learn from definitions.

Both arms use the same data order, supervision, optimizer, and initial
weights. Nominal dense compute is matched; measured times vary (fixed
35.04 s total, adaptive 41.34 s total, training loop only, shared CPU).
Free generation stops only on generated newline or a fixed 12-byte
limit, independent of the true output. Old semantic, memory and correction
benchmarks are established constrained single-byte targets; their scores
are one-byte prediction accuracy, not free-text generation. They are jointly
trained from scratch, not a test of retention from an inherited checkpoint.
Code held documents are source-disjoint and screened for 32-byte overlap
using the project's existing SequenceData helper.

## Actual CPU results

| Panel | Fixed query exact /96 | Adaptive exact /96 | Fixed/adaptive BPB |
|---|---:|---:|---:|
| Seen | 8 | 8 | 1.665 / 1.653 |
| Withheld composition | 1 | 1 | 2.609 / 2.571 |
| Depth three | 3 | 3 | 2.056 / 2.036 |
| Held APIs | 4 | 3 | 2.647 / 2.785 |

All eight arm/panel aggregates have **0/48 paired exact**. The nearest
training program control (given parsed program fields offline) yields 2,
6, 5, and 8 exact /96 respectively, and 0, 1, 1, 1 paired exact /48.
The full interpreter oracle is exact by construction, not a neural
baseline. Adaptive query feedback does not produce an actual execution gain
over the same-budget fixed-query architecture on these tests.

| Held old panel | Fixed exact | Adaptive exact | Fixed/adaptive BPB |
|---|---:|---:|---:|
| Code /4096 | 1324 | 1315 | 3.886 / 3.927 |
| Semantic /64 | 24 | 27 | 1.196 / 1.203 |
| Memory /64 | 9 | 8 | 3.481 / 3.446 |
| Correction /64 | 13 | 14 | 3.268 / 3.241 |

Thus the candidate is not promoted. Minor teacher-forced loss changes do
not establish useful computation, and capacity is only examined through
small held depth extrapolation. Additional learned intermediate state
structure or broader training may be needed, not simply more read hops.
Four tests cover prefix causality, holes, gradients, matched parameter
counts and noncopy pair construction. Raw outcomes and checkpoints are
saved with SHA256 digests. The ablation script loads and replays every
checkpoint, then toggles query feedback without retraining. All four checkpoints
replayed all held outputs and BPB exactly. Switching the adaptive checkpoints
to fixed queries changes aggregate seen/composition/depth-three/API exact
from 8/1/3/3 to 7/2/3/1; both-pair correctness remains zero. Switching fixed
checkpoints to adaptive queries changes 8/1/3/4 to 7/1/3/5, again with zero
pairs. This is a causal intervention on a trained feedback path, not evidence
of an autonomous algorithm.

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.memory_execution.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.memory_execution.ablation
PYTHONPATH=src:. python -m pytest tests/test_memory_execution.py
```
