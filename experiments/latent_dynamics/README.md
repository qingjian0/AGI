# Free-running latent dynamics, sharing the actual byte model

Run (fresh random initialization; no pretrained inputs):

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.latent_dynamics.run
```

Three equal-width, equal-initialization, equal-data/step conditions use
`UnifiedSequence(width=32, memory=True)`: the strong joint NLL-only baseline,
four-step imagined latent dynamics, and a mismatched-future control. No extra
trainable head, external parser, token IDs beyond bytes, or runtime oracle is
used. At an independently selected anchor, consume the observed prefix. Then
repeatedly compute expected embedding under the model's own byte distribution
and update its actual recurrent and delta-matrix state. At horizon (k):

```
e_{t+k} = softmax(logits_{t+k-1}) @ E
s_hat[t+k], logits[t+k] = transition_theta(e[t+k], s_hat[t+k-1])
s_true[t+k] = stopgrad(transition_theta(E[x[t+k]], s_true[t+k-1]))
L = joint_NLL + .5 * mean(cos_distance(s_hat, s_true))
```

The cosine objective gives equal weight to first recurrent state and contextual
matrix. The target branch consumes genuine observed continuation bytes. Online
imagined states depend only on observed prefix and its own forecasts, not
future bytes. The shuffled branch targets the next row's latent continuation;
not a perfect independence control because common source fragments can overlap,
but it preserves sample/distance compute. Expected embedding is a differentiable
mean-field relaxation, not exact probability marginalization; the teacher is
the current model with gradients stopped, not a pretrained model. Shrinking
latent variance can improve this distance without preserving useful knowledge.

Training uses the current seven source-separated CPython code modules and the
same raw Boolean/memory/correction tasks as UnifiedSequence; a fifth diagnostic
task learns raw record histories from offline causal mutations (copy, mod-10
addition, swap). Every generated pair changes the query's true result while
preserving the byte multiset of the observed history. These are **synthetic
structured intervention tasks**, not open-ended program understanding. Held
panels vary depth (4 seen-depth, 8 extrapolation), symbols (held names uvwx),
and random operation ordering, excluding exact held prompts from training.
Single-digit answers are compared as unconstrained model argmax over all 256
bytes. Same-observation order-insensitive paired accuracy is provably 0.
No labels are supplied to the latent objective on these observed histories.
The independent real behavior panel tests three different CPython function
families from the previous behavior benchmark; fixed 24-byte output budget,
no correct answer or target output length in the prompt, and no evaluation
labels in training. Demonstrations are supplied; this is a limited behavior
test, not general natural-language understanding.

Actual sample exposures (may repeat) and optimizer updates are logged. Same
parameter/data/step conditions are **not compute-matched** because imagined
and shuffled objectives incur additional transitions. Held source digests,
forecast distances, wrong-row distances, state between-row variances,
all exact and paired outcomes, actual weights and wall-clock training times
are recorded in the result bundle. No default architecture or objective is
promoted from a lower latent distance alone.

## Main measured result (810 updates; 3 seeds × 3 arms × 90)

| Mean across seeds | NLL | Imagined | Shuffled target |
|---|---:|---:|---:|
| Held code BPB (lower better) | 4.19186 | 4.20451 | 4.23185 |
| Held Boolean exact /192 | 91 | 91 | 92 |
| Held memory exact /192 | 26 | 26 | 28 |
| Held correction exact /192 | 15 | 22 | 15 |
| Seen-depth intervention exact /192 | 22 | 20 | 21 |
| Unseen depth 8 exact /192 | 23 | 24 | 21 |
| Depth 8 + new names exact /192 | 25 | 33 | 33 |
| Paired exact per intervention panel /96 | 0 | 0 | 0 |
| Held real API full output /72 | 0 | 0 | 0 |
| Four-step correct latent distance | 0.13575 | 0.10365 | 0.07711 |
| Four-step wrong-row latent distance | 0.28287 | 0.22337 | 0.12449 |
| Teacher hidden between-row variance | .08548 | .07982 | .07157 |
| Teacher matrix between-row variance | .002733 | .001721 | .000797 |
| Training seconds/90 updates | 10.03 | 19.52 | 21.05 |

All arms have exactly 29,409 model parameters, 34,560 actual code target byte
exposures and 360 answer bytes each for Boolean, memory, correction and
intervention per seed/arm. Each dynamics arm also consumes 2,880 latent
trajectory state targets per seed, entirely from the already-observed
code/history. The reduced auxiliary distance does not imply better reasoning:
the wrong-row training control achieves the lowest correct latent distance
while losing more of the distinction between different examples and
decreasing state variance. In all three seeds code BPB worsens with true
imagined training, and no complete real API output or strict paired
intervention succeeds. We do not promote this objective as a default.

Additional targeted anti-shrinkage test: since the primary cosine objective
may encourage similarity even across unrelated rows, the optional
`--contrastive --out experiments/latent_dynamics/contrast` uses the same data
and initialization but adds a per-state hinge margin (.2) favoring the actual
future over a rolled wrong-row latent target.

The targeted follow-up completed 270 additional AdamW updates: 3 seeds × 90.
Mean code BPB 4.20204; held Boolean/memory/correction exact 93/30/27 of 192;
intervention seen/deeper/new-name exact 19/23/23 of 192, zero paired successes,
and real API free generation 0/72. Compared with plain imagined training,
four-step correct distance rises to .12408, wrong-row distance increases
to .35140; the separation .22732 exceeds NLL .14713 and plain imagined .11972.
Teacher matrix variance increases to .004068 (NLL .002733), partly addressing
the latent shrinkage diagnostic, but first recurrent variance remains below
baseline (.07928 vs .08548). Mean training time 16.48 s. This is a narrowly
useful falsification of the distance-only training target, not evidence of
autonomous causal understanding. None of the objectives passes a broad held
capability gate; retain only as research options.

Total 1,080 actual updates; four first-seed checkpoint reloads reproduced prior
task metrics exactly. Five regression tests and Ruff passed.
