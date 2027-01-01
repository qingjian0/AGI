# E318-E — source-family holdout and silent-inversion controls

This first executable E318-E slice adds three deterministic controls without
changing E317 or the E318-A/B/C/D implementations:

1. **Source-family holdout:** fit pooled and context-conditioned calibration on
   families alpha/beta, then query unseen family gamma. Context calibration
   must return no posterior and therefore abstain. Pooled calibration is
   reported as a comparator, not treated as evidence that family transfer works.
2. **Exact silent inversion:** even- and odd-parity correctness worlds have
   identical pairwise correlation structure but opposite joint orientation.
   The pairwise models must be identical while the full-joint posteriors reverse.
   This is an identifiability counterexample, not a stochastic performance claim.
3. **Delayed anchor:** a fixed 21-outcome block with 10 agreements and a
   three-tick verification delay must not decide before the final label arrives;
   it should detect the declared downward shift at tick 24.

## Reproduce

```bash
PYTHONPATH=src python -m experiments.e318_e.run
PYTHONPATH=src python -m pytest tests/test_e318_e.py
```

The JSON output records each invariant. This is an initial protocol-control
slice, not completion of the full E318-E acceptance gate. Still pending:
10-seed source-family holdout, multiple unseen dependency combinations,
matched-coverage prospective thresholds, false-alarm estimation across stable
streams, delay/anchor-budget sweeps, per-seed intervals, and CPU/runtime
measurements. E318-F promotion remains blocked.

## Interpretation

A context-keyed model that has no calibration for a held-out family should
abstain. The pooled model can emit a posterior, but this experiment does not
establish that the posterior is valid for the held-out family. Pairwise
correctness correlations cannot orient all higher-order dependence patterns.
A delayed anchor can orient the declared positive-control shift only after
independent labels arrive; it cannot solve global inversion before grounding.
