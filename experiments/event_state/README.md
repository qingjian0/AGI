# Causal event evidence: learned recurrent numeric state

Previous event experiments could detect boundaries in disjoint-emission streams
from surprise but could not produce the correct free response. Here we isolate
the transition/readout bottleneck by training a small recurrent readout on the
actual causal prediction evidence, using archived content predictors
(`../experience_structure/{541,547}_content.npz`, each 20,466 parameters).
No boundary labels enter the readout or its optimization, and the frozen
prediction model sees observed episode bytes only (not the query delimiter,
answer or answer length). Previous predictors had count/length supervision;
this is *not* a from-scratch unified model.

For each observation the gate network computes
`h = tanh(W[e, first]+b)`, retention `g=sigmoid(Ah+a)` and
increment `d=Bh+c`; then `s <- g*s+d` with padding masked. A learned linear
readout predicts two real numbers directly at the end of the observed stream,
rounded only for numeric exact-pair scoring. There is no programmed count or
last-boundary subtraction in neural inference. This is a task-specific numeric
readout, **not** unrestricted byte generation. Its 374 new parameters are
identical across arms, and the first-position indicator is shared.

Two paired data/initialization seeds (541,547), 2,048 fresh training episodes
per seed, 600 AdamW updates per arm, batch 32, matching sampled indices,
initialization, features dimensionality and optimizer. 2,400 actual updates,
76,800 episode exposures, four new checkpoints. Only the evidence channel
differs: prior entropy, or actual observed surprise. Both arms use frozen
features from the same inherited predictor. No code replay or old ability
training; do not infer language retention. Test panels are fresh, and exact
train/held prompt overlap is checked; fixed emission family and query target
schema remain supplied. Held paired examples split the last event into two
with a changed group, matching original total length. Overlapping emissions
make the true boundaries non-identifiable.

## Actual results, both seeds pooled

| Panel | Entropy | Surprise | Train-only unsupervised threshold + scripted readout |
|---|---:|---:|---:|
| Same regime | 140/512 | 170/512 | 502/512 |
| Longer events | 0/512 | 0/512 | 406/512 |
| More events | 24/512 | 34/512 | 422/512 |
| Overlapping emissions | 123/512 | 0/512 | 0/512 |
| Both counterfactual members correct | 0/256 | 2/256 | 251/256 |

The threshold comparator fits only the 2,048 fresh training prompts' surprise
values (no boundary labels), then explicitly counts detected transitions and
subtracts the last transition from length. Thus its high result demonstrates
available information, not learned autonomous execution. Known-group lookup is
also exact on disjoint-emission panels (including paired); its results and per
episode raw numeric predictions/labels are in results.json. Surprise shows
small same-regime count/length benefit but never succeeds on longer episodes;
on the second seed many-event exact drops 11→8/256 and overlap exact is zero.
The entropy overlap result reflects a distributional shortcut, not actual
boundary recovery.

Audit reports learned retention per channel on longer prompts. Mean gate
raised to the 40th power (diagnostic proxy, not actual products) spans
0.0013–0.5714 for surprise seed 541 and 0.0127–0.4064 for seed 547; soft
forgetting may explain length failure but this is not causal proof.
No promotion: the strongest baseline decisively exceeds both neural arms.
Future work needs genuinely composable learned state transitions with
noncontractive retention where supported by evidence, rather than simply
adding more continuous channels.

## Reproduce

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.event_state.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.event_state.audit
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest tests/test_event_state.py
```

CPU only, torch as recorded in result. Raw results include actual predictions,
gold pairs, exact vectors, matching training hash and inherited/new checkpoint
SHA256. Audit includes baseline exact vectors, F1 and gate diagnostics.
Tests confirm mask invariance and finite parameter gradients, absence of
target/hidden-boundary influence on input evidence, and prefix causality.
