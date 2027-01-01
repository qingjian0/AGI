# 16/19/26 — Budgeted independently verified evidence

A follow-up to noise_dependence, not a neural-training result. 5 seeds,
400 worlds/seed/condition, 3 regimes × 2 anchor costs = **12,000 distinct
condition-worlds, 48,000 paired arm-world evaluations** (the same underlying
world/random tapes are deliberately reused across costs and stress conditions,
so not independent replications across conditions). 8 source regimes,
6 target bits each, 3 initial ballots per target (144 cost units), then 72
additional units per world. Every arm spends exactly 216 units. An anchor
costs 4 or 8 units, including distinct independently resolved reference
truth and source response; this is a declared cost model, not real measured
anchor economics. No target truth labels given at inference.

## Model and mathematical boundary

Truth Y uniform independent, group source polarity C~Bernoulli(.3), raw
latent bit Z=Y xor C. Source vote V=Z xor E with private independent error
P(E=1)=.12. Each anchor compares a different known-truth reference response
in the same regime, giving mismatch A=C xor E'. The known private error
rate and prior are deliberately supplied to all arms. Conditional on C,
reference error E' is independent. Since Y is uniform, the raw evidence
distribution is invariant to C; repeated targets do not identify source
orientation even with infinitely many ballots. With posterior q=P(Z=1),
r=P(C=1), target posterior P(Y=1)=q(1-r)+(1-q)r. Without anchors r=.3,
confidence is at most .7. Update log odds by ±log((1-p)/p). Calculate
expected reduction in the sum of marginal binary target entropies for each
possible anchor and ballot, then choose the largest reduction per cost.
Greedy selection is not globally optimal; posterior conditional confidence
is not simultaneous family-wise confidence. A 90% threshold is a reporting
operating point, not an externally validated acceptance certificate.

All comparison arms have the same initial evidence and engine: repeat
spends all 72 units on highest-gain target ballots; uniform spends maximum
affordable units on round-robin anchors then remaining units on ballots;
adaptive_anchor selects highest group entropy gain among anchors but
uses the same anchor count; mixed chooses both types per unit cost.
Observation tapes are pre-generated and hidden to every policy until bought.

## Measured result (5 seeds pooled)

At 90% marginal confidence threshold (conditional error among accepted):

| Scenario | Cost | Method | All-target accuracy | Coverage | Accepted error |
|---|---:|---|---:|---:|---:|
| stationary | 4 | repeat | 70.340% | 0% | undefined |
| stationary | 4 | uniform | 89.817% | 55.984% | 1.911% |
| stationary | 4 | adaptive_anchor | 93.135% | 67.002% | 2.590% |
| stationary | 4 | mixed | 93.843% | 84.434% | 4.061% |
| stationary | 8 | uniform | 85.817% | 46.179% | 4.787% |
| stationary | 8 | mixed | 86.483% | 55.159% | 5.233% |
| local drift 15% | 4 | mixed | 80.677% | 84.514% | 17.839% |
| shared anchor mismatch 15% | 4 | mixed | 80.434% | 84.032% | 18.771% |

At cost 4, stationary mixed buys mean 14.9 anchors (versus 18 uniform);
any accepted error occurs in 824/2000 worlds (uniform 327/2000). Thus
coverage expansion comes at real error cost even in the correctly
specified regime. Cost 8 substantially reduces attainable coverage.

Stress 1: each target independently flips from assumed group orientation
with .15 probability, persistent across its votes; anchors stay at group
orientation. Stress 2: all reference anchors in each group share an extra
unobserved .15 polarity flip; distinct ground-truth items do not ensure
same source regime or conditional response independence. Mixed wrongly
accepts at least one target in 1996/2000 and 1654/2000 worlds respectively.
Even under independently generated target and reference labels, anchor
transfer correctness cannot be inferred from source identifier alone.
A conservative bound would need externally justified *conditional*
contamination probability; if a fraction epsilon of posterior outcomes
is arbitrary, P(Y=1) lies in [(1-epsilon)p, (1-epsilon)p+epsilon], so
epsilon=.15 prevents a .90 robust acceptance on either side. The
experiment does not estimate or certify such epsilon.

Decision: retain as explicit opt-in research utility, not default
promotion. New directions: separately verified reference regime association,
unknown private rates, representative random audit labels, sequential
family-wise confidence, independent held-out task environments. No claim
of automatic truth determination, autonomous learning, or AGI.

Reproduce (NumPy, Python CPU):
```
PYTHONPATH=src python experiments/anchor_budget/run.py > /tmp/anchor_budget.json
PYTHONPATH=src python -m pytest tests/test_anchor_budget.py
```
