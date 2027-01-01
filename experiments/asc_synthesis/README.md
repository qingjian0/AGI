# ASC-7 — Active formula synthesis

Run `PYTHONPATH=src:. python experiments/asc_synthesis/run.py` from the repository root with Python 3.12. Standard library only.

The learner enumerates up to two commutative operators over old/new digits, copy flag and constants 1–3. Addition saturates at 15. Equivalent outputs on all 180 changed-digit transitions collapse to 651 representatives. No oracle labels enter this enumeration. Both modes of pairs whose sum is divisible by three are reserved for evaluation.

Up to three calibration transitions minimize expected survivor count under a uniform candidate prior, covering literal and copy first. Each radius costs four endpoint queries under a monotone cutoff assumption. A unique candidate must survive three additional sampled training transitions (seed 42), stopping on disagreement. The outside rule initially fooled selection after two transitions and scored 4/60. The audit was added after seeing this failure, so rejection here is a regression check. It cannot guarantee detection of arbitrary exceptions. random_unique counts audited unique outcomes across 32 random selection seeds with the same caps.

ASC-6 fits the identical observations including audit rows. ASC-7 reloads JSON before evaluation. correct counts exact radii out of 60 per rule. Each of 30 ordered pairs gets 12 depths with both root actions and a leaf write available. An independent endpoint simulation checks the resulting plans. actions includes failed attempts. A fixed literal root then leaf always succeeds in 720 actions per rule. ASC-7 uses 1656 across three rules versus 2160 fixed. This measures execution actions only, excluding search, calibration and enumeration. Same-value transitions and larger domains are untested.
