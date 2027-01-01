# 16/19/26 — fixed-budget common-mode noise counterexample

Extends shared_noise.py and unknown_noise.py with correlated error stress,
not a neural-learning result. 5 seeds, 93 dimensions, 64 ballots/dimension,
2,000 independent worlds/seed/condition, 80,000 distinct panel worlds,
240,000 arm-world evaluations, budget 6,976 observation units per world.
For private noise p=.05 and common flip c, a pair disagreement estimates
2p(1−p), **not** true marginal error c+p−2cp; shared flip cancels. Calibration
512 pairs vs 512 source+resolved truth. Ground truth counts one unit in
this toy cost model; actual reliable independent anchors may cost much more.

Fixed-horizon binomial cutoff uses independent calibration upper bound
(.002 failure probability) plus union bound over 93 dimensions (.008).
Requires stationary representative marginal and independent trial errors.
Persistent common flips violate temporal independence even with accurate
marginal. Markov bound assumes only a stable marginal, but abstains in all
tested regimes (zero coverage), not an improvement or practical detector.
The original unbounded stopping rule does not automatically resolve shared
errors or lack of orientation; report cap-induced abstentions.

At common c=.4 with iid repeated errors, disagreement-calibrated method makes
at least one wrong accepted in 9,952/10,000 worlds; independently verified
marginal gives 2/10,000, but no fully accepted world. At persistent c=.1/.2,
both binomial methods have wrong accepts in all 10,000 worlds. Distribution-free
Markov abstains completely. No promotion. See raw paired rows; no claim that
different source identifiers imply independent ground truth.

Reproduce with NumPy, SciPy installed (CPU):
```
python experiments/noise_dependence/run.py > /tmp/noise_dependence.json
PYTHONPATH=src python -m pytest tests/test_noise_dependence.py
```
