# ASC-19 — Risk-gated skills under pose uncertainty

Run from the repository root on Python 3.12:

    PYTHONPATH=src:. python experiments/asc_risk/run.py
    PYTHONPATH=src:. python -m unittest experiments.asc_risk.test_risk experiments.asc_temporal.test_temporal

ASC-16 proposes an action every step. Candidate ASC-18 skills must start with it and make full Manhattan progress from the most likely pose. Each pose contributes its weight times the product of required free-cell probabilities. Conditional independence is an approximation. Rank by estimated clearance times length. Gate entry at 0.65 and check the next step again before continuing. Retain the executed action in visit history. No collision or ground truth is fed to the policy.

Paired seeds 1152–1183, 9x9 bounds, 80 unknown non-goal cells, known compass controls and goal, hidden start, independent 10% sensor bit flips, 128 entries, 48 actions. Unchecked sets the gate to zero but retains ranking. Collisions count attempted moves without displacement. Risk used skills on 49/595 steps, interrupting six of 18 starts. Results are exploratory. One additional arrival over Temporal on 32 episodes cannot establish general superiority. No learned failure costs, probability calibration or planning speedup are claimed.
