# E318 extension — context-conditioned reliability and higher-order dependence

Extend source_stability and EvidenceCalibration, without replacing the new
delayed anchor monitor. 10 seeds × 600 independently simulated resolved
calibration worlds, 4,096 held worlds per seed; five channels, a copied
triplet reliability .8 in version 1, .2 in version 2, remaining independent
channels .75. Metadata version/family given, not discovered. Same calibration
data for pooled and context fits; context marginal baseline has equal metadata.
90% posterior threshold fixed; not coverage-matched. Unknown context abstains
and uses neutral .5 solely for Brier diagnostic. Scenario rows are paired
interventions, not extra independent worlds.

```
PYTHONPATH=src python experiments/source_stability_robust/run.py > /tmp/source_context.json
PYTHONPATH=src python -m pytest tests/test_source_stability_robust.py
```

Stable case (40,960 worlds):
| Baseline | correct | wrong | abstain | Brier |
|---|---:|---:|---:|---:|
| pooled joint | 9237 | 1014 | 30709 | .15140 |
| context joint | 18392 | 537 | 22031 | .10817 |
| context marginal | 31403 | 4983 | 4574 | .16969 |

Hidden inversion preserves visible votes and context exactly; context joint
now has 18,392 wrong accepted. Swapped metadata yields 4,570 correct, 2,026
wrong, 34,364 abstain. Unseen version abstains all 40,960. No default promotion.
Guard rejects repeated episode or verification IDs, unknown/incomplete
contexts; identical IDs can identify duplicates, but distinct IDs do not
prove independent provenance. Full joint cost O(contexts × 2^channels).
Exact three-channel even/odd parity fixtures share zero pairwise correctness
correlation and .5 marginals, yet joint posterior for 000 differs (.984848 vs
.015151). This enumeration is a counterexample, not independent experimental
observations. No claim of neural learning, latent source discovery or
unconditional drift detection.

Retrospective equal-coverage diagnostic: choose exactly the top 25% by
confidence without using labels for ranking. Across 10,240 accepted worlds,
pooled joint 9,206 correct/1,034 wrong, pooled marginal 9,197/1,043,
context joint 9,955/285, context marginal 9,954/286. Context metadata helps;
joint provides no meaningful advantage over matched-info marginal at this
coverage. This is not a prospective threshold.
