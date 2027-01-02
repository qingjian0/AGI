# Causal residual state and retention (2027-01-02)

This experiment follows the failure of the inherited byte model on noncopy
causal/nuisance interventions. Does a causal gate over a *frozen shared state*
protect previous skills while adding a reusable computational state? It tests
a different mechanism than gradient projection, replay scheduling, or
consistency KL. The residual is learned from the same answer-byte and old-task
supervision, not explicit roles or hidden answers.

## Model and controls

Let h be the established causal recurrent/associative state with the inherited
809_constant checkpoint frozen. An additional GRU forms r, and the output
logits are

    logits = base_logits + 8 * sigmoid(gate(h)) * tanh(delta(r)).

The static control uses a vector of ones instead of h in exactly the same
gate. Both residual models have 44,259 total parameters, 14,817 trainable;
the full fine-tune reference has 29,442 total/trainable. The latter is an
unmatched parameter-count reference, not an equal-architecture competition.
The new adapters start from identical random initialization within each
seed and exact zero logit correction. The gate can act on every observed
byte without task ID. The architecture is an experimental wrapper around
the formal shared byte model, not a default replacement.

Bounded logit correction limits each logit change but does not guarantee
retention of the original decision; stored old weights alone do not guarantee
old behavior.

## Data and procedure

Two data and adapter initialization seeds; 100 AdamW updates each arm.
Each seed's four panels contain 128 distinct training quadruples / 512
prompts (two expression families, short/renamed), with matched batches and
explicit disjoint exact prompts relative to held panels. The same batch
content hash verifies input/target identity for all three arms. All arms
receive four old-task replay streams from SequenceData, same code documents
and sampling. No external pretrained weights. Inherited checkpoint was
originally trained from scratch within this repository.

The held panels include 48 quadruples/192 distinct prompts: short, renamed,
and overwritten with two causal and two nuisance variables. The two
expression families sub and square-add are known in training. Every held
reference has at least one digit absent from the full prompt. References are
generated offline by real CPython evaluation of restricted generated
assignments/expressions. A parser/exact interpreter answers all references;
it is not a runtime module or baseline trained from the same samples.
Inference for new panels is prompt-only greedy, fixed cap 16, newline stop.
The first-distinguishing-prefix diagnostic is separately labeled,
teacher-forced, not free inference. The old semantic/memory/correction
tests have one-byte output by task contract; old task evaluation follows
the previous helper. Held code BPB is teacher-forced on independent textwrap
windows, excluding any matching training 32-gram. These are limited
synthetic programs and actual code bytes, not unrestricted code
understanding. Exact prompt exclusion is for this round only, not an
audit of every earlier model's training set.

## Reproduce

From repository root with PyTorch CPU and NumPy:

    PYTHONPATH=src:. OMP_NUM_THREADS=1 python experiments/causal_transfer_state/run.py --steps 100
    PYTHONPATH=src:. OMP_NUM_THREADS=1 python experiments/causal_transfer_state/validate.py
    PYTHONPATH=src:. OMP_NUM_THREADS=1 python experiments/causal_transfer_state/gate_audit.py

Weights are compressed NumPy state dictionaries; all source/ref/output
records, old scores, hashes, exposure counts and results are in results.json.
Exact replay uses the same software/data hashes. Post-hoc gate values are
descriptive only and do not establish causally correct selection.

## Results (actual)

600 optimizer updates, 6 checkpoints, 4,800 new prompt exposures, 307,200
old code-byte targets and 3,600 single-byte old-task targets.

| Held aggregate over the two data seeds | Full fine-tune | Static residual | Dynamic residual |
|---|---:|---:|---:|
| Code BPB (lower better; warm 3.513384) | 3.532158 | 3.560315 | 3.523932 |
| New answer BPB (unweighted mean of six panels) | 2.708005 | 3.202155 | 3.298376 |
| New free exact (384 per arm) | 0 | 0 | 0 |
| New strict quadruples (96 per arm) | 0 | 0 | 0 |
| Old semantic one-byte exact (48; warm 20) | 22 | 22 | 22 |
| Old memory one-byte exact (48; warm 8) | 3 | 4 | 3 |
| Old correction one-byte exact (48; warm 4) | 10 | 5 | 5 |

Both seeds show smaller code drift from the warm baseline with dynamic
routing than with static routing, but both remain worse than warm. New
answer BPB worsens versus the static arm in both seeds; all 1,152 final
free predictions are incorrect, and old memory degrades relative to warm.
No candidate is promoted. The frozen backbone preserves stored weights,
not function, so this does not solve continual learning or establish
positive transfer. A new state built *only* from the existing compressed
representation may still lack indispensable binding information.

## Research relation

Frozen-backbone adapter approaches and routing are existing research
directions, not a novelty claim. For context see the primary preprints
[Continual Prompt Tuning for Dialog State Tracking](https://arxiv.org/abs/2203.06654)
and [Latent-LoRA](https://arxiv.org/abs/2607.23837). This experiment does not
reproduce those papers (their architectures and benchmarks differ), and
uses no external pretrained checkpoint.

Post-hoc routing audit: dynamic gate mean on old independent code all
positions vs new short subtraction prompt final positions was
0.3264 vs 0.7539 (1531) and 0.3199 vs 0.7590 (1537); static gates
were 0.8136 and 0.7782 throughout. These position sets are not matched
for syntax or byte identity, so the difference can reflect a surface
domain cue, not semantic relevance. All six weights were reloaded,
all final output/metric records exactly reproduced, and prefix/masked
byte tests passed. Frozen backbone tensors exactly match the base
checkpoint in every residual arm.
