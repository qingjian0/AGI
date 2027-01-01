# Evidence dependence: calibration before confidence

Addresses the failure in compact courses 296–299, 315–317: real-world source
independence is not given, high reliability is not independence, and a coherent
incorrect source can dominate. The existing numeric selector only honors
externally supplied group labels. This optional core component learns a joint
law of source correctness from **previously verified** episodes; it does not
assume known groups or use the current answer. It requires stable channel IDs,
an externally resolved historical calibration target, and an unchanged source
distribution. No automatic promotion.

For binary candidate support vector v, let n(v) count the historical correctness
patterns, and let a=0.5. Under equal prior and symmetric noise,
P(H1|v)=(n(v)+a)/(n(v)+n(complement(v))+2a).
Compare against the product of separately estimated channel marginal
likelihoods, with the same calibration and current evidence. Inference takes
one distinguishing answer from each channel; missing, repeated, unmatched, or
non-discriminating evidence causes abstention. Exact candidate maps and query
family are given, as in the 316 choice subproblem. 32 counts at 5 channels;
general storage scales exponentially, so the implementation caps at 12.
No neural training, new operator discovery, or language understanding claim.

## Reproducible result, CPU

Base SHA: 400520ba657de2226c6035e49f6284fecb10dab6.
Three seeds (271,349,503), 500 verified calibration episodes per seed/regime
(3000 total); fresh 4000 episodes per seed, regime, scenario (72,000 total).
Five observations per target; all arms see identical queries and responses.
The clone regime has three channels sharing the same 20% error and two
independent 20% error channels. Marginal and joint fits use identical history.
No source-group labels enter either fit. Independent regime has five independent
channels. Shift tests change current errors without recalibration.

|regime, test|marginal correct/wrong/reject %|joint correct/wrong/reject %|
|---|---:|---:|
|cloned, matched, threshold .51|80.10/19.90/0|89.73/10.27/0|
|cloned, matched, threshold .90|76.88/7.04/16.08|50.82/0.68/48.50|
|cloned, common shift, .90|79.90/20.10/0|79.90/20.10/0|
|cloned, reversed shared source, .90|19.49/28.67/51.84|13.16/3.19/83.65|
|independent, matched, .90|74.38/0.68/24.94|78.08/1.40/20.52|
|independent, reversed shared source, .90|18.99/28.61/52.40|19.26/45.61/35.13|

Primary matched clone gate passes in each seed (errors 768→422, 793→403,
827→407 of 4000). Confidence tradeoff is real: severe rejection at .90. In a
shift to one common error the joint approach accepts wrong answers about 20%
even at .90. In a shifted independent calibration the joint fit can increase
errors. **No general promotion.** An unlabeled target with all five answers
wrong together is observationally indistinguishable from a correct consensus
when the target is flipped. More repeated votes cannot break this symmetry.
Next: source stability monitoring with independently verified delayed targets,
querying independently grounded interventions, and open-set challenge budgets.
This calibration is not a substitute for the 317 open-set gate or the
trainable raw-byte model; retain earlier selector as baseline.

Re-run: `PYTHONPATH=src python experiments/evidence_calibration/run.py`.
Results are deterministic JSONL with calibration counts and per-seed outcomes.
Full package regression: 36 pytest tests passed and Ruff passed. No paid compute.

## Exact silent inversion regression

Run `PYTHONPATH=src python experiments/evidence_calibration/silent_inversion.py`.
Ten paired balanced binary episodes per world, same visible bytes, channel IDs,
queries and candidate mappings. Only hidden labels flip, giving 20% and 80%
shared source error. All four existing selectors answer every episode and
have conditional errors 20% and 80%, summing to 100%. This is an exact
counterexample, not a large sample or model training. Fit uses 125 weighted
enumeration rows, not independent empirical observations. No unlabeled
monitor can distinguish the paired traces.

Positive control: independent known 90%-accurate anchor agrees 74% vs 26%;
with 21 independent anchored episodes, one query per tick with three-tick
label delay, a fixed block majority detector decides at tick 24, exact
false-alarm probability 0.8803%, detection probability 99.1197%. Copied anchor
agrees 100% in both worlds and cannot flag inversion. Anchor quality, independence,
stationarity and cost are explicit assumptions; these are orientation
detection outcomes rather than per-target accuracy. No general promotion.
