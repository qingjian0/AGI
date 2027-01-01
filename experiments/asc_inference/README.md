# ASC-15 — Prospective localization

Run from the repo root with Python 3.12:

    PYTHONPATH=src:. python -m unittest experiments.asc_inference.test_inference experiments.asc_particles.test_particles
    PYTHONPATH=src:. python experiments/asc_inference/run.py

Particles reproduces ASC-14. Stratified merges motion branches at each destination before incorporating observations. Each occupancy marginal is averaged by branch mass with missing entries at the 0.75 prior. This approximation loses correlations across cells but keeps distinct positions represented when capacity permits. On 9x9 maps the 128-entry budget permits every nonterminal position.

Active uses that filter. At position confidence <= 0.8 it evaluates four actions against all 16 possible noisy sensor outcomes. For each outcome take the largest joint mass of that reading and destination, then sum over outcomes and add goal arrival probability. This estimates one-step arrival or correct localization under the approximate model. A 0.12 bonus favors the ASC-14 planner proposal and a 0.06 penalty per previous attempt discourages loops. Extra computation is not included in action counts.

Paired seeds 128–191, 64 episodes per condition, 48 actions maximum, independent 10% sensor bit flips. Bounds, controls and goal known. Initial position hidden. Accuracy is pooled correct pre-action estimates divided by actions including failed episodes. Different policies visit different states. Map error is the final pre-action Brier score over hidden cells. All methods share starts and sensor flip sequences for matching steps.

With 80 hidden cells, 341/1316, 430/1290 and 453/1282 positions were correct respectively. Active solved 57/64 vs 53/64 for ASC-14. At 32 hidden cells Active used 867 vs 834 actions and tied ASC-14 on arrivals. Filtering alone had the lowest map error at 32 and 80 hidden cells. This is a small synthetic comparison without a claim of statistical significance or general navigation capability.
