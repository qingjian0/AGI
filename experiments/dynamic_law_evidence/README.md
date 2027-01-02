# Fresh trajectory evidence versus historical law certainty

A persistent finite-law posterior cannot certify its own hypothesis family.
The preceding affine-only experiments accepted many quadratic endpoints
incorrectly even when the posterior was degenerate. This experiment separates
historical law hypotheses from *fresh, current-window* transition certificates.

For a deterministic map T on n finite states, let D be the partial map of
fresh observations. If the complete d-step trajectory from x follows edges
in D, every completion T consistent with D has exactly the same endpoint.
Proof by induction on d: at each step the unique observed successor is
shared by every completion. This certificate requires neither affine
structure nor injectivity, but does require clean, stationary transitions
until execution. Incomplete traces abstain (a conservative rule, not all
possible endpoint certificates). Historical evidence only provides
contradiction witnesses on repeated keys, not current-window certification.
A fresh contradiction invalidates the window. Different historical/current
outputs from the same deterministic input witness a change under noiseless
assumptions; absence of disagreement does not establish stability.

The opt-in agi_ai.dynamic_law_evidence helper validates finite states,
tracks old/current observations, shift witnesses and conflict, and prioritizes
queries on the first unobserved edge of each pending actual trajectory.
This is explicit active graph traversal, not a learned transition law.

## Matched experiment

Free CPU only. Five seeds x 256 worlds x five conditions x three budgets
(2,4,6) x four methods = 76,800 world-setting evaluations, 307,200 fresh
observations and 153,600 endpoint decisions. Within seed/condition/budget
the four arms have identical worlds, two historical anchors, two distinct
target starts, depth 16 and query count. Across budgets/modes the same
worlds are reused, not independent samples. Only queried oracle responses
are exposed to the policy; true map used for offline scoring. Each arm can
query any of 11 states. Current queries never repeat, so within-window
contradiction monitoring is tested separately (not informative here).

* random_fresh: random distinct current keys; same conservative certificate.
* active_fresh: first incomplete trajectory until complete; fill spare
  queries with historical key checks then random.
* active_anchor: spends first query auditing first historical anchor.
* affine: query by candidate diversity, infer affine family from current
  observations and historical keys (fresh values override old duplicate
  keys), accept only singleton endpoint over remaining hypotheses.

Stable affine (including constants), stable quadratic, random law switch,
adversarial random law preserving both historical keys, and late switch
which occurs immediately **after** the final fresh observation. Last case is
a deliberately indistinguishable future change, not a stationary case.

## Actual B=4 results

Each cell correct / wrong (out of 2560 endpoint decisions) across 1280
worlds. Residual decisions abstain.

| Condition | Random fresh | Active fresh | Active anchor | Affine |
|---|---:|---:|---:|---:|
| stable affine |147 / 0|595 / 0|539 / 0|2560 / 0|
| stable quadratic |155 / 0|1264 / 0|975 / 0|0 / 0|
| silent switch |134 / 0|1260 / 0|964 / 0|3 / 3|
| preserves anchors |144 / 0|1277 / 0|965 / 0|0 / 4|
| late switch |22 / 129|101 / 505|84 / 479|263 / 2297|

Shift witness in silent-switch worlds: random 734 / 1280, active 805,
anchor 1202. Anchor checks improve shift evidence at cost of completing
fresh trajectories. In stable quadratic worlds all arms' current affine
family empty but none witnesses change. In adversarial anchor-preserving
worlds none witnesses change even though the actual law can change away
from those keys. Thus rejecting an affine hypothesis family is distinct
from identifying real temporal drift. None witnesses late shifts.

This addresses unknown-family overconfidence only in a clean stationary
query window; late-switch counterexample explicitly defeats the guarantee.
No neural updates, no autonomous law discovery, no semantic claims, no
promotion. The active method needs external random-access query access,
state identities and known target depth. In-family affine inference is
much more efficient than conservative arbitrary-map trajectory tracing.
No noise-robust certification. Read results.json for all seed/condition
and budget counts, including exact paired endpoint counts.

Reproduce: PYTHONPATH=src:. python -m experiments.dynamic_law_evidence.run
Test: PYTHONPATH=src pytest tests/test_dynamic_law_evidence.py

Integrated hardening: public history/current mapping views and status flags
are read-only, initial history copied. Trace skips complete cycles only
after observing each relevant edge; no extrapolated unobserved edge.
Additional regressions cover accidental evidence mutation and exact
depth 10^12 on a fully observed cycle. Entire 76,800-world-setting run
was repeated with the optimized helper and results.json was byte-identical.
Six tests pass. This is bounded-state deterministic tracing, not a general
long-context neural speed claim.
