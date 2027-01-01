Run from the repository root after installing the train extra.

    python -m agi_ai.train --routing
    python experiments/routing/compare.py

Each seed freezes its own 160-step HybridModel before fitting two routers on test_unified.py and test_silent_inversion.py (2,778 positions). Neither file enters the suffix store. Both routers start at 6:1:1 and take 100 full-batch Adam steps on the same calibration labels. Constant masks all features. Dynamic uses peak probability, margin, entropy and pairwise agreement. Fusion retains the original fixed weights without calibration. BPB uses a probability floor of 1e-12. Lower is better.

The three historical splits have already been inspected. Raw and raw_tests use raw_numeric.py and test_raw_numeric.py from bba9566. All files share a repository and windows overlap. Seeds measure training variation only. For inference use seed zero weights.json with the original training suffix store and load dynamic_0.json into Router(True) or constant_0.json into Router(False). Other seeds require retraining their backbone. The original prediction default is unchanged.
