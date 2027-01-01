# Experiments

All experiments must be reproducible and falsifiable.

## Required record

Each experiment directory should contain:
- config.yaml: task generator, model, compute budget, seed, and thresholds;
- README.md: hypothesis, baseline, ablations, expected failure modes, and reproduction command;
- results.jsonl: append-only per-run measurements;
- artifacts/: logs and outputs, excluding large model weights.

## Required fields per run

- experiment_id
- run_id and timestamp
- commit_sha
- hypothesis_id
- task_suite and version
- split and seed
- model / algorithm configuration
- hardware and runtime
- input/output sizes
- quality metrics
- TTFT and single-request accepted decode tokens/s
- memory / power metrics when available
- pass/fail threshold and outcome
- artifact references

## Rules

- Fix pass thresholds before running the experiment.
- Keep raw results; do not overwrite failed runs.
- Do not mix warm and cold latency.
- Do not substitute batch throughput for single-request throughput.
- Do not compare different hardware or context budgets without clearly labeling the difference.
- Preserve negative results and failed replications.
- An experiment is not complete until its result is reproducible from the recorded configuration.

## Implemented benchmark

[317 — learned numeric coordinates, independent evidence, and open-set challenges](317/README.md). The core implementation is in src/agi_ai/numeric_cognition.py, with deterministic CPU experiments and fixed-budget tests.

[Evidence calibration — learned dependence and source-shift counterexamples](evidence_calibration/README.md). Optional research implementation; not promoted.

[Unified reader](unified/README.md) and [hybrid byte generator](hybrid/README.md) are the existing shared-model benchmarks. The core is in src/agi_ai/unified.py; its given-similarity controls and source calibration are not autonomous cognitive discovery.

[Continual adaptation](continual/README.md) extends HybridModel with a matched-target replay experiment and preserved weights. [Silent source inversion](evidence_calibration/README.md#exact-silent-inversion-regression) and the certified coordinate transition test are mandatory negative controls; do not promote an ambiguous or insufficiently grounded answer.

[Raw numeric binding](raw_numeric_binding/README.md) connects learned byte/span
roles to existing numeric coordinates and the shared scorer, including the
unchanged published hybrid checkpoint. It retains the supplied grammar and
fixed latest-read baseline; there is no autonomous operator-discovery claim.

[State stream](state_stream/README.md) adds exact state carry and masked writes to
the shared RelationState implementation. [Adaptive memory](adaptive_memory/README.md)
learns episode-conditioned slot reads, but does not beat the same-support analytic
control. [Fusion transfer](fusion_transfer/README.md) tests three-expert robustness
under new heldout files; no promotion. [Core transfer](transfer_core/README.md)
measures matched task exposure, gradient interference, projection and alternation;
negative transfer remains. All experiments use CPU and preserve failed arms.

[Writer saturation](writer_saturation/README.md) tests frozen-codebook gain
interventions: saturation aggravates fixed-route interference, while the
overlap heuristic loses to simple fixed gains. [Dual writer](dual_writer/README.md)
compares fixed dual directions with equal storage delta and exact table controls.
[Partition transfer](partition_transfer/README.md) tests equal-parameter writer
partitioning, reducing local training interference but not achieving positive
transfer. [Nonlinear world](nonlinear_world/README.md) probes held coordinate
pairs and unseen triple parity with raw observations and counterfactual tests.
None promoted as a default model.

[Relation transfer](relation_transfer/README.md) demonstrates restricted shared-law
sample-efficiency transfer with a fixed relational composition prior; stronger
known-family analytic control remains dominant. [Latent switch](latent_switch/README.md)
removes the supplied transition boundary; neural segmentation did not beat the
analytic changepoint posterior. [Source stability context guard](source_stability_robust/README.md)
compares context-conditioned and pooled reliability, with parity, spoofed metadata
and silent inversion counterexamples; no default promotion.

[Learned composition](learned_composition/README.md) removes the fixed truth
table but retains operation IDs and a shared latent pair law. [Core relation](core_relation/README.md)
tests transfer with the actual shared Core and exposes negative transfer and
old byte regression. [Semantic code](semantic_code/README.md) tests executed
Python behavior on held templates against sorted-byte and exact controls.
[Noise dependence](noise_dependence/README.md) falsifies confidence guarantees
under common-mode errors with matched evidence budgets. The cognitive
snapshot tests now reject nested mutable aliases and malformed schema/collections.
All are CPU experiments; no broad semantic or AGI promotion. The added SciPy
train dependency supports the fixed-horizon inference test and existing
shared-noise research. Historical experiments reading project files as corpus
must use their stated pinned commits after edits to cognition.py.
