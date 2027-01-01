# Bounded corruption and uncertainty of source provenance

Prior path_uncertainty produced high-confidence errors when the same wrong
source supplied the original report and the audit. This study models each
source lineage as one vote, not each observation as one vote. It derives
a conservative finite-sample binary certification rule with explicit
abstention, and tests the failure of unknown shared provenance.

For n declared independent groups, at most k may be arbitrary. On each
precommitted prefix of n distinct groups, assume the remaining honest
groups have independent error probability at most p. Conditional
stochastic domination also works if the honest error probability is
bounded conditional on preceding honest errors and the set/order of
honest groups is precommitted. If the candidate answer has s supporting
groups, the probability of this much support when it is wrong is at most

    Pr(k' + Bin(n-k', p) >= s),  k'=min(n,k).

Reason: replace each corrupt vote by a guaranteed wrong vote, then bound
the remaining independent errors by Bernoulli(p). Increasing k' cannot
decrease the tail. Unlike posterior confidence, this is an unconditional
false-accept test under assumptions. For B precommitted possible prefixes,
threshold alpha/B and union bound allow early stopping. It does not
promise conditional error among accepted answers, simultaneous multi-episode
coverage, or validity if provenance/group corruption assumptions fail.
The first observation per group is used; repeats cannot boost certification
or resolve within-group changes. Coarse grouping all possibly dependent
sources as one lineage is pessimistic and sacrifices coverage.

Experiment: 5 seeds, 1000 base worlds per regime per seed, 4 regimes =
20,000 worlds. Each world has 32 declared groups, four duplicate aliases
per group, true binary target; honest independent 12% error. Clean,
three arbitrary wrong groups (random locations), three stale wrong groups
(fixed locations), and 32 secretly common-lineage groups with 12% common
flip. Seven policies share world/tape: naive alias independence,
group-aware cap, group guard k=3, unique-group-first k=3, unique-group-first
with early stopping, k=8 sensitivity, and pessimistic all-may-share
coarsening. Every fixed policy receives 8 or 24 observations, sequential
policy consumes no more than same cap. Across both caps 280,000 arm-world
evaluations, not independent trials across arms. Hypothetical observation
cost is identical per call and no real monetary cost or external data is
claimed. No neural optimization.

Results /5000 worlds per regime (correct/wrong/abstain, actual cost):

| regime, budget | naive alias | group-aware k=0 | group-aware k=3 | unique-first k=3 |
|---|---:|---:|---:|---:|
| clean, 8 | 4906/19/75 | 4952/25/23 | 4371/0/629 | 4687/0/313 |
| bounded bad, 8 | 4689/57/254 | 4787/71/142 | 3467/2/1531 | 3968/3/1029 |
| stale, 8 | 4672/71/257 | 4772/80/148 | 3435/8/1557 | 4036/3/961 |
| bounded bad, 24 | 4981/5/14 | 4996/3/1 | 4996/3/1 | 4999/0/1 |
| hidden common, 24 | 4438/562/0 | 4438/562/0 | 4438/562/0 | 4438/562/0 |

At cap 24, clean early-stop uses 38563/5000=7.71 mean calls versus 24
(3.11x less, same 5000/5000 correct in this sample); bounded bad uses
46038/5000=9.21 calls, correct 4996 wrong 4, versus fixed 4999/0/1;
stale uses 45502/5000=9.10 calls, 4995/5/0. At cap 8, early-stop
sacrifices coverage. Bounded bad unique-first k=3 cuts unconditioned wrong
accepts from 57 to 3 at identical call budget while correct decreases
from 4689 to 3968. Group-aware k=0 alone is not sufficient.
Hidden common causes 562/5000 wrong accepts across all non-coarse
24-cap arms despite modeled alpha=.05. Increasing k to 8 does not cover
32 dependent lineages. Coarse all-may-share abstains 5000/5000 under every
condition/budget; this is the honest cost of refusing to assume provenance.
No promotion; external independent source identity and performance
verification or abstention remain necessary.

Reproduce: `PYTHONPATH=src python experiments/provenance_guard/run.py`.
Results and validation logs included. Three tests pass; Ruff clean.
