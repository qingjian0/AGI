# Learn unknown temporal boundaries from raw observations

Builds on nonlinear_world at the previous round, which was supplied a boundary.
Reference checkout 192a6ff; no source document input. Four-bit observations
and outcomes for 12 ordered distinct support states (query and one random
one-bit neighbor withheld), hidden rule sampled from pairs of coordinates
with XOR/AND/OR. Training only pairs involving coordinate 0; held pair
excludes coordinate 0; held triple XOR lies outside training family.
Independent prior rule and current rule can coincide even in switching
episodes, so true boundary is not necessarily identifiable. Train .5
stationary and .5 random cut at position 1–11, no boundary supplied.
Independent 5% outcome flips on support only, clean queries.

Random-init near-parameter-matched flat MLP (1717 parameters), versus soft
latent split network (1677). Latter learns common record/query encoder,
prefix/suffix mean representations for every possible cut, sigmoid expert
per suffix, and softmax mixing scores for each possible cut. Mixture trained
with query BCE only, no latent labels. Three seeds, 800 Adam steps per
arm, 64 episodes per update, 4,800 total updates. Not matched FLOPs.
Analytic comparison uses broad known catalog (22 candidates, deliberately
includes held structural families); same observations and noise parameter.
Stationary-only posterior, last-four-window posterior, and full marginal
change-point posterior with .5 stationary prior. Not learned autonomous
rule discovery; diagnostic strong baseline with additional structural prior.

## Reproduce

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python experiments/latent_switch/run.py
    PYTHONPATH=src python -m pytest tests/test_latent_switch.py

3 seeds, 2048 independent episodes per condition per seed, one-bit
counterfactual held out from support. Results retain accuracy, paired
correctness, changed-output pairs, Brier, and cut argmax absolute error.
The segment mix is query-conditioned and uncalibrated as a true cut
posterior. It may prefer incorrect boundary while predicting correctly.
Analytic comparisons share support information, but know operator catalog
and corruption model; unlike neural models have no optimization exposure.

| Regime | Flat % | Segment % | No change % | Recent 4 % | Marginal cut % |
|---|---:|---:|---:|---:|---:|
| seen stationary |70.39|70.67|97.02|77.46|95.95|
| seen switching |68.95|68.99|75.10|74.24|80.86|
| held pair stationary |60.22|59.86|97.05|76.89|96.09|
| held pair switching |56.95|56.36|74.17|73.94|80.22|
| held triple stationary |44.60|44.71|99.15|69.04|97.88|
| held triple switching |44.81|45.35|74.54|66.91|81.51|

Held pair switching both counterfactual answers correct 31.35→31.28%;
only changed-output cases 11.12→10.50%, analytic marginal cut 67.45%.
Held triple changed-output pair 10.26→10.73%, analytic 74.15%.
Mean absolute cut error on held-pair switching 5.414 vs analytic 4.256.
No stable generalization advantage from learned segmentation; no promotion.
Analytic marginalization improves over fixed no-change/sliding window on
switching but slightly loses when stationary. This is a negative-result
research probe, not a unified model or autonomous lifelong learner. The
strong template catalog remains supplied. Next investigate representation
of cross-record relations and latent rule composition rather than additional
fixed timing heads.
