Run from the repository root with the train extra installed.

    python -m agi_ai.train --hybrid
    python experiments/hybrid/compare.py

The four training files and the prior evaluation file are unchanged from 0ac4ead. Five test modules form a second pool. Only __init__.py was added after inspecting both pools. All are from the same repository and may share boilerplate. Windows overlap. Ten seeds measure initialization and sampling variability only.

Each run uses the previous 160 steps and the same sampled examples, with more parameters and compute. The 8-byte neural context emits 256 probabilities and a gate. The learned gate trails equal mixing. The suffix store uses all training windows once, consuming additional memory. Rebuild it from those sources alongside seed-zero JSON weights. No evaluation labels enter the store. Hybrid refers to the learned gate. Fusion uses fixed weights of 75% interpolated suffix memory and 12.5% each local and neural. The comparison script also reports unsmoothed longest suffix backoff. Breakdown arrays count total correct and correct outside the 64-byte copy window. Scores measure byte prediction only.
