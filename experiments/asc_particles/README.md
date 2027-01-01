# ASC-14 — Bounded pose inference with per-particle maps

Run from the repository root with Python 3.12:

    PYTHONPATH=src:. python -m unittest experiments.asc_particles.test_particles
    PYTHONPATH=src:. python experiments/asc_particles/run.py

A pose hypothesis carries independent Bernoulli free-cell probabilities conditional on its trajectory. Motion branches on blockage and sensor likelihoods update neighboring cells. Reaching the goal ends the episode, so surviving trajectories exclude goal arrivals. If every hypothesis disappears, restart from the current reading. Initialization scans feasible non-goal coordinates. After each update systematic resampling caps retained particles, with up to two branches per particle before pruning. Grid storage still grows with visited cells. No enumeration of complete maps.

The planner takes four posterior quantiles when top position mass exceeds 0.8 and twelve otherwise. Each votes using ASC-11 shortest paths on thresholded and optionally optimistic maps. Repeated actions at the same most likely position incur a penalty. This is approximate planning. Quantile voting was selected after inspecting seeds 0–63. Reported runs use seeds 64–127, paired across settings.

The agent knows 9x9 bounds, goal, cardinal controls and 10% independent bit noise. It sees only four adjacent passability bits and nontermination. Hidden cells are sampled from the 80 non-goal cells. The simulator chooses a reachable non-goal start, without revealing it. The prior assigns 0.75 free probability to unknown cells. The action budget is 48 including collisions. ASC-13 used a different budget and seeds.

localized counts correct top-position estimates before actions. map_error is the mean squared free-probability error over all hidden cells before the final move. prior_error uses the constant prior. Full uncertainty with 32 particles performs worse than the prior on this metric, even though 55 of 64 targets are reached. At 128 particles, 59 targets are reached but only 325 of 1176 position estimates are correct. Successful navigation does not establish accurate localization.
