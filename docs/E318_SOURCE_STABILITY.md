# E318 — Source stability, dependency learning, and anchored evidence selection

Status: E318-A/B/C prototypes and an initial E318-D adapter are committed. E318-E now has an initial deterministic protocol-control slice in `experiments/e318_e/`: source-family holdout, exact silent-inversion pair, and delayed-anchor positive control. The full E318-E acceptance gate remains pending; E318-F promotion review has not started. This experiment extends the E317 candidate selector and optional evidence-calibration component without replacing either baseline.

## 1. Research question

Can a system learn useful source-dependence estimates from previously resolved episodes, detect when those estimates stop matching current evidence, and use independently verified anchor observations to prevent silent common-mode inversion?

The target is not to infer arbitrary causal provenance from answer agreement. Identical visible traces can arise from independent sources or from copied sources. Without provenance metadata, interventions, or an independently grounded anchor, these cases can be observationally indistinguishable.

## 2. Current baselines and known limits

- E317 learns competing numeric-coordinate candidates from mixed observations and selects among them using source-group votes. Its current Evidence.group is supplied by the experiment; it is not inferred by the learner.
- E317 final strict-margin result: 116 correct, 1 wrong, 83 abstentions across 200 worlds. In a shared-known-source condition it abstains on all 200.
- When a common erroneous source is incorrectly labeled as independent, the strict selector makes 28 errors in 200 worlds.
- evidence_calibration.py learns a joint binary correctness-pattern distribution from previously resolved episodes. It requires stable channel IDs, independently resolved historical targets, and a sufficiently stable source distribution.
- The evidence-calibration experiment demonstrates that a common source shift can make a previously calibrated joint model confidently wrong. Its silent-inversion control proves that unlabeled observations alone cannot identify a global label flip.

These are restricted synthetic results, not general source-understanding capability.

## 3. Hypotheses

H1. Joint correctness-pattern calibration can outperform independent marginal calibration when source dependencies remain stable.

H2. A small stream of independently verified anchor outcomes can detect some source-distribution changes before the system continues making high-confidence decisions.

H3. A dependency-aware selector can improve the accuracy/coverage trade-off over treating all channel IDs as independent.

H4. If no valid anchor or provenance signal is available, explicit abstention is preferable to claiming that a common-mode inversion has been detected.

## 4. Representation contract

Keep three concepts separate:

- channel_id: stable identity of an evidence-producing channel;
- dependency hypothesis: a learned or externally declared relationship between channels;
- verification_group: an independently grounded unit used to count evidence for a particular decision.

Do not overload Evidence.group to mean all three.

Each resolved calibration episode records:
- episode_id and timestamp;
- channel_id set and channel availability;
- candidate identity and independently verified target;
- per-channel correctness labels;
- query family and difficulty;
- source-version metadata when available;
- anchor provenance and verification delay.

Current-target answers must never be used as their own calibration labels.

## 5. Candidate methods

Compare the following under matched observation and query budgets:

A. E317 strict-margin selector with supplied source groups.

B. Independent marginal reliability estimates.

C. Existing full joint correctness-pattern calibration.

D. Pairwise dependency graph with shrinkage toward independence when evidence is sparse.

E. Joint calibration plus delayed-anchor drift monitoring and selective abstention.

F. Always-abstain and majority-vote controls.

The dependency graph is a predictive approximation, not a causal provenance graph. The full joint model is retained as a small-channel reference; its exponential state space must be reported.

## 6. Drift and anchor protocol

1. Fit calibration only on an initial set of independently resolved episodes.
2. Freeze the fitted calibration before each test stream.
3. Stream new evidence with stable channel IDs and controlled dependency changes.
4. Reveal independently verified anchor labels only after a fixed delay.
5. Update drift statistics only when the delayed label arrives.
6. Separate the decision made before the anchor arrives from the decision made after recalibration.
7. Permit a source to be quarantined only under a predeclared rule.
8. Preserve the pre-drift and post-drift calibration snapshots.

An anchor is valid only when its correctness is independently established; a second channel that merely copies the first is not an independent anchor.

## 7. Required scenarios

- stable independent sources;
- stable copied-source clusters;
- partial copying with independent residual channels;
- common-mode error-rate increase;
- common-mode label inversion;
- one-channel inversion;
- channel replacement and channel-ID reuse;
- missing and delayed anchors;
- novel dependency combinations;
- candidate family outside the learned candidate set;
- adversarially correlated but differently named channels.

Include an exact silent-inversion pair: two worlds with identical unlabeled visible traces and opposite hidden target labels. The system must not claim to distinguish them before independent grounding arrives.

## 8. Metrics

Report all outcomes over the full world denominator:

- correct, wrong, and abstained decisions;
- wrong accepted rate and coverage;
- Brier score and log loss where calibrated probabilities exist;
- calibration error by channel and by dependency regime;
- drift detection delay;
- false alarm rate;
- anchor count and verification delay;
- queries per decision;
- performance before and after recalibration;
- memory and runtime cost.

Report per-seed outcomes and paired intervals. Do not pool repeated rows from the same world as independent samples.

## 9. Split and reproducibility rules

- Split by generated world and source-family, not by individual observation rows.
- Keep calibration, threshold-selection, and final evaluation worlds disjoint.
- Freeze all thresholds before final evaluation.
- Use at least 10 seeds for the full comparison.
- Sweep anchor budgets and delays as declared experimental factors.
- Save raw episode records, configuration, source hashes, and commit SHA.
- Keep the E317 and evidence-calibration implementations unchanged as baselines.
- Reproduce the exact final run from the recorded command before promotion.

## 10. Proposed acceptance gates

These are proposed gates for E318, not achieved results:

1. Stable-regime wrong-accepted rate must not exceed the strongest existing baseline by more than 1 percentage point at matched coverage.
2. Under declared common-mode shifts, the anchor-assisted method must reach at least 95% drift detection within the declared anchor budget, with false alarms no higher than 1%.
3. On the exact silent-inversion pair, the system must abstain before receiving a valid independent anchor; it must not claim pre-anchor detection.
4. After a verified anchor update, report the full recovery curve and all errors during the delay window.
5. On unseen dependency combinations, report calibration and coverage separately; no extrapolation claim from the fitted dependency graph alone.
6. No method is promoted if gains disappear under source-family holdout or matched-budget comparison.

## 11. Implementation sequence

E318-A: typed channel/dependency/verification records and deterministic fixtures.

E318-B: pairwise dependency estimator and small-channel joint-model comparison.

E318-C: delayed-anchor drift monitor prototype committed in `src/agi_ai/source_stability.py`. It queues independently grounded anchor outcomes, reveals them only at their declared verification tick, and makes a one-shot exact-binomial fixed-block decision against a frozen baseline. The deterministic test reproduces the 21-observation, three-tick-delay example (10 agreements; p-value 0.008803244; decision at tick 24). This is a conditional synthetic positive control, not proof that real anchors are independent or stationary. Full stream-scenario evaluation remains pending.

E318-D: initial adapter committed as `select_mapping_with_dependency_guard` in `src/agi_ai/source_stability.py`. It keeps E317 candidate generation unchanged, merges channels whose shrunk pairwise dependence reaches a frozen threshold, and conservatively merges under-observed pairs rather than treating missing evidence as independence. Unknown channel IDs abstain. This connected-component guard is a predictive heuristic; it is not causal source discovery. Synthetic unit coverage is committed, while source-family holdout and matched-budget performance evaluation remain pending.

E318-E: initial deterministic source-family holdout, silent-inversion, and delayed-anchor controls committed in `experiments/e318_e/`. Multi-seed evaluation, matched-coverage prospective thresholds, false-alarm estimation, calibration plots, anchor-budget/delay sweeps, and CPU cost reporting remain pending.

E318-F: promotion review. Keep the existing selector as default unless the full gates pass (not implemented).

## 12. Non-goals

- No claim that answer agreement reveals true source ancestry.
- No claim that a finite channel-correlation model discovers causal structure.
- No AGI claim from synthetic evidence selection.
- No replacement of the learned numeric candidate generator.
- No architecture promotion based only on confidence or coverage.

## 13. Immediate next deliverable

Run E318-A/B/C/D/E against the existing E317 and evidence-calibration fixtures, preserve both baselines, and investigate whether richer source topologies or partially observed channels give E318-D a gain beyond strict unanimity, add calibration plots, complete anchor-budget/delay sweeps and resource profiling, and review every gate before any promotion. The adapter must be compared with supplied-group E317, independent marginal calibration, full joint calibration, and always-abstain controls.
