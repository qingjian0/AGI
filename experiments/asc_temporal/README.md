# ASC-16 — Fixed-lag pose smoothing and visit correction

Run from the repository root with Python 3.12:

    PYTHONPATH=src:. python -m unittest experiments.asc_temporal.test_temporal experiments.asc_inference.test_inference experiments.asc_particles.test_particles
    PYTHONPATH=src:. python experiments/asc_temporal/run.py

Smoother uses ASC-15 actions unchanged. Each executed transition stores a reverse kernel from the previous pose masses and free-cell estimates, normalized over predecessors for each nonterminal destination. Propagating current belief backwards estimates earlier poses. This approximation inherits the merged map assumptions of ASC-15. A restart clears the window.

Temporal also moves each of the last four action penalties to its revised most likely origin before planning. Older credits remain fixed. Total counts and nonnegativity are checked after each action. The current filter receives no ground-truth corrections. No cross-episode learning or hierarchical planner is included.

Paired seeds 192–255, 9x9 maps, 128 entries, 48 actions and 10% bit noise as in ASC-15. Accuracy counts correct current estimates divided by all actions. Eligible counts only positions followed by four more nonterminal readings. Original and revised score the same eligible positions before and after smoothing. Ground truth stays in the evaluator. Different policies produce different trajectories. Action totals include failed episodes and exclude compute overhead.

With 80 hidden cells, passive smoothing corrected 149 estimates and broke 34 out of 1052 eligible positions. Feedback reduced total actions from 1307 to 1194 with 60/64 arrivals for both. With 32 hidden cells, both reached 64/64 and feedback reduced actions from 772 to 747, while map error increased from 0.14616 to 0.14831. These small synthetic samples do not establish a general improvement.
