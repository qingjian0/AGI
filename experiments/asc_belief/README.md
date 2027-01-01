# ASC-13 — Joint position and occupancy inference

Run with Python 3.12 from the repo root:

    PYTHONPATH=src:. python -m unittest experiments.asc_belief.test_belief
    PYTHONPATH=src:. python experiments/asc_belief/run.py

This isolates localization. Unlike ASC-12 it assumes known cardinal controls, a known goal and a mostly known 9x9 map. Three non-goal cell occupancies are hidden, giving eight candidate maps. The agent receives no current coordinate, collision flag or displacement. It gets a four-bit compass-aligned passability sensor with independent flips of known probability, plus implicit nontermination. The evaluator samples a reachable non-goal start uniformly. The filter starts with equal weight per feasible map-position pair, a simplifying prior that does not match the map generator.

Each action pushes mass through deterministic ASC-11 motion. Nonterminal observations exclude the goal. Bayesian likelihoods update both map and location. Score each move by expected remaining shortest distance plus a penalty for indistinguishable predicted noiseless observations. A repeat penalty discourages retrying the same action at the same rounded posterior. This heuristic was added after inspecting loops on development seeds 0–127. Seeds 128–255 evaluate the final settings separately. Each episode allows 32 moves.

initial counts correct top-position guesses on first observation. localized counts correct pre-action guesses across all actions. map_exact scores the highest-weight map before the last action, including arbitrary ties and unseen cells. solved counts arrivals. No terminal coordinate enters inference. Navigation can succeed with incorrect position guesses and incomplete maps. Full joint enumeration grows exponentially in uncertain cells and is capped at eight.
