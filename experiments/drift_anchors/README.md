# Sequential independent-audit allocation under changing source regimes

Follow-up to anchor_budget, where a static entropy policy misaccepted
drifting evidence. Each episode has five time periods, six source groups
and five fresh independent uniformly random binary targets/group/period.
Source polarity C may change at each period, and conventional reference
mismatch D may change independently. Raw target ballots reveal
Z=Y xor C with independent 12% private noise. Ordinary anchored
references reveal C xor D; a separately independently audited probe
reveals C, both with conditional independent 12% noise. No target
labels supplied to inference. This is a deliberately specified simulated
observation channel, not autonomous discovery of source reliability.
There is no neural training.

Posterior over four states (C,D) propagates with a Kronecker transition
matrix using supplied hazard rates .18/.12 and supplied initial priors
.3/.1. Retain joint previous/current state during observation updates.
Source change posterior is the sum of masses where previous C differs
from current C; decision threshold .5. Target posterior marginalizes C.
For adaptive allocation evaluate expected marginal target entropy gain
under either type of probe, taking the greater gain/cost subject to
the remaining budget. This is one-step greedy planning, not optimal
longitudinal planning or a calibrated joint confidence guarantee.

Every arm receives three initial raw ballots/target, at cost one each,
plus 36 observation cost units per period. Ordinary anchors cost three;
independent audited probes cost six. Fixed anchors buy 12 round robin
ordinary probes, fixed audits buy six round robin independent audits;
both adaptive and fixed policies exhaust exactly 36 units (verified).
The stationary baseline uses the same four latent states but zero
transition hazards; dynamic anchors alone isolate the strong effect
of modeling temporal changes. All arms use the same observation tapes.
Five seeds, 300 base worlds per seed, three regimes, four arms:
4,500 condition-worlds, 18,000 arm-worlds, 225,000 decisions per
condition-arm. Conditions share base random tapes deliberately; not
independent replications across conditions. Cost is hypothetical
and not measured wall-clock/economic cost.

| Condition | Method | All-target accuracy | Coverage at .90 | Conditional wrong | C-change recall | False alarm |
|---|---|---:|---:|---:|---:|---:|
| stationary | stationary anchors | 85.09% | 42.20% | 4.99% | n/a | 0% |
| stationary | dynamic anchors | 84.38% | 12.42% | 5.17% | n/a | 2.31% |
| stationary | fixed audits | 85.14% | 52.05% | 2.51% | n/a | 9.90% |
| stationary | adaptive audits | 90.91% | 56.79% | 3.53% | n/a | 4.08% |
| drift | stationary anchors | 68.66% | 34.74% | 21.93% | 0% | 0% |
| drift | dynamic anchors | 70.48% | 11.04% | 6.24% | 53.06% | 9.24% |
| drift | fixed audits | 85.14% | 46.56% | 4.76% | 53.55% | 9.49% |
| drift | adaptive audits | 86.79% | 52.57% | 5.50% | 38.56% | 3.99% |
| confounded audits | fixed audits | 67.49% | 43.65% | 23.54% | 43.57% | 14.02% |
| confounded audits | adaptive audits | 69.78% | 51.57% | 25.81% | 32.26% | 7.86% |

All-target accuracy includes abstained answers. Adaptive allocation buys
5.40 independent audits per period on average (vs six fixed), and
achieves a useful accuracy/coverage tradeoff only under the declared
trusted audit model. Entropy gain does not optimize drift detection:
recall deteriorates with adaptive allocation. No promotion. To falsify
identifiability, when prior C,D are uniform and symmetric, the
transformation (C,D,Y)->(1-C,1-D,1-Y) leaves all target ballots and
ordinary reference surprises invariant; even arbitrarily many ordinary
references leave the posterior probability of C at .5 under these
assumptions. A supposed audit that actually measures C xor D
rather than C breaks the inference guarantee and generates the final
stress condition. Correctness and independence require external
justification; no certificate for arbitrary unknown hazards/confounding.
No simultaneous family-wide confidence bound.

Reproduce:
```sh
PYTHONPATH=src python experiments/drift_anchors/run.py > /tmp/drift_anchors.json
PYTHONPATH=src python -m pytest tests/test_drift_anchors.py
ruff check src/agi_ai/drift_anchors.py tests/test_drift_anchors.py experiments/drift_anchors/run.py
```
