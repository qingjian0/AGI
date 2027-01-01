Run from the repository root with Python 3.11+ and a suitable PyTorch build.

    python -m pip install -e '.[train,dev]'
    python experiments/unified/replay.py
    python -m agi_ai.train
    python experiments/unified/analyze.py
    python -m pytest

Use --device cuda --output /tmp/gpu only on a free CUDA runtime. Recorded runs used CPU. Optional torch tests skip in dev-only CI.
Baseline replay calls the frozen three-policy probe (correct, wrong, abstain), numeric fit and source calibration. Sources and code corpus are from 2b84e17. Pilot used evaluation seeds 90000–90009. Final evaluation uses 190000–190009 with the same training seeds and adds controls. Seed zero weights are JSON state_dict tensors. No pretrained weights.

One shared row scorer learns to combine votes. Engineered features include suffix overlap, recency, agreement, channel accuracy and mutability. Fixed scores use eight times similarity. The last-match control wins on overwrite memory. The binary transition family copies coordinates, with fresh demonstrations per action. Training uses six coordinates and one step. Rollout uses twelve coordinates with 20 demonstrations per action and reports exact final states. The evidence reversal correction requires 256 separately verified events from the current regime. Wrong90 is unconditional error mass, paired with coverage. Code predicts one byte from the preceding 64, testing only evidence_calibration.py. Other source files may share fragments. No semantic or general planning claims.
