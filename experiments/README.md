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
