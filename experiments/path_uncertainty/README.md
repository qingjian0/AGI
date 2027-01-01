# Conditional path reliability with noisy audits

The prior path-directed policy checks every visited node in order with an
exact oracle. Here audit answers have a 2% symmetric categorical noise
rate. The posterior is learned from a separately seeded 100,000-report
calibration set, under a supplied two-symbol observation family. There
are 128 discrete keys, nine reports per key, and 25% revision probability.
The latest-report posterior is calibrated by equality pattern; unobserved
alternatives share residual probability only for one-symbol histories.
This family/likelihood is provided, not discovered.

For a candidate path ending at a self-loop, including the terminal edge,
the product of the individual posterior probabilities of its edges is a
lower bound on endpoint+hop-count correctness under correctly specified
independent edge posteriors. This is *not* a distribution-free guarantee.

Allocate the next audit to the least certain edge on the current MAP
path, recomputing the route after each audit. Update using a categorical
Bayes rule, allowing repeated independent audits. Compare global adaptive
Bayes and stronger path/global overwrite baselines, auditing the least
certain uninspected key; the path overwrite baseline uses remaining global
keys if the current path is fully checked. All policies spend exactly 32
or 64 calls per world; repeated queries consume budget. Compare ungated
and thresholds .5/.8/.95 with abstention counted separately.

Five seeds, three depths (12/48/96), four regimes, six episodes per
condition = 360 condition-worlds and 2880 paired policy/budget evaluations.
Thresholds are postprocessing on identical runs, not independent samples.
Noise tapes are paired by key and world. Mixed corresponds to calibration;
late changes revision timing; shared adds 5% persistent report corruption;
coupled uses the same incorrect value for the audit on those corrupted keys.
The last setting violates the independent-audit assumption and exposes
non-identifiability: repeated agreement is not independent confirmation.
No neural optimization or external data. Small synthetic experiment only.

Run: `PYTHONPATH=src python experiments/path_uncertainty/run.py`.

## Actual matched-cost results

64 audits per episode, aggregate 90 worlds per regime; correct/wrong/abstain:

| regime | overwrite global | overwrite path | Bayesian global | Bayesian path | Bayesian path threshold .95 |
|---|---:|---:|---:|---:|---:|
| mixed | 57/14/19 | 42/20/28 | 84/3/3 | 88/1/1 | 60/1/29 |
| late | 40/25/25 | 44/25/21 | 60/13/17 | 79/4/7 | 60/0/30 |
| shared | 19/25/46 | 34/24/32 | 22/29/39 | 63/3/24 | 60/0/30 |
| coupled | 19/21/50 | 19/18/53 | 22/24/44 | 24/23/43 | 24/23/43 |

The strongest ungated baseline under mixed and late is Bayesian global.
Path-based auditing improves it in these panels, but not in a manner
robust to shared audit corruption. In the coupled regime 23/47 accepted
outputs remain wrong **even with threshold .95**. A world with truth A
and an audit source always returning B is observationally identical to
a world with truth B and an honest source, when the report source shares
the same bias; no number of identical-channel queries can resolve this
case. Keep optional, do not promote. A six-episode-per-cell study is too
small for a general security or calibration claim.
