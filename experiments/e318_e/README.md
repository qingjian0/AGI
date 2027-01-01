# E318-E — source-family holdout and robustness evaluation

E318-E contains deterministic identifiability controls plus a 10-seed CPU
benchmark. It keeps E317, pooled evidence calibration, and context calibration
as separate baselines.

## Reproduce

```bash
PYTHONPATH=src python -m experiments.e318_e.run
PYTHONPATH=src python -m experiments.e318_e.evaluate > /tmp/e318-e.json
PYTHONPATH=src python -m pytest tests/test_e318_e.py
```

## Evaluation protocol

- Ten independent seeds.
- Train on alpha/beta only; gamma is held out by source family.
- Separate validation episodes select each method's confidence cutoff for
  planned 25% coverage. Equal-confidence ties are broken by a stable hash of
  the episode ID, never by the target label. The resulting cutoff and tie-key
  boundary are frozen before test evaluation.
- Test reports full denominator, correct/wrong/abstained decisions, realized
  coverage, and wrong-accepted rate for seen and held-out families.
- A separate 100-stream-per-seed anchor control estimates false alarms under
  the frozen 0.74 baseline and detection under the declared 0.26 shift.
- Anchor budget/delay sweep: 15, 21, and 31 verified outcomes crossed with
  0, 3, and 7 verification-delay ticks; 100 streams per seed, mode, and cell.
- E317 majority, E317 unanimity, and the E318-D context-specific dependency
  guard process the same three-channel observations with the same discriminating
  query budget. The unanimity control uses min_groups=3/min_margin=3; in the
  current three-channel fixtures, its decisions exactly match the E318-D guard.
- Seed-level Student-t 95% intervals are reported instead of treating all
  episodes across seeds as independent replicates.
- Exact parity fixtures test the inability of pairwise correlations to orient
  higher-order silent inversion.

## Interpretation and limits

The held-out context model abstains because the family key was absent from its
fit data. This is correct open-set behavior, not evidence that it learned the
new family. Pooled methods are exposed to a distribution shift and serve as
comparators. Matched-coverage comparisons apply to the seen-family test using
thresholds selected only on the separate validation split; actual test coverage
is reported and may differ from 25%.

Anchor stream results are synthetic and assume independently grounded labels,
stationary baseline agreement, and independent anchor outcomes. The budget/
delay sweep exposes the detection/false-alarm trade-off; decision tick is
sample size plus configured verification delay. The positive
control does not establish real-world anchor quality. E318-E is not complete
until output has been reproduced from the recorded main commit, calibration
plots and per-seed intervals are recorded, CPU/memory costs are reviewed, and
all declared acceptance gates pass. No E318-F promotion is implied.
