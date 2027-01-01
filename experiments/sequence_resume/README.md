# Deterministic CPU training interruption and recovery

A reusable checkpoint API records model tensors, optimizer moments and steps,
PyTorch CPU RNG, global Python RNG, explicit per-task data RNGs, and next
update cursor. Writes use a same-directory atomic replacement; loading uses
the restricted weights-only loader. Matching architecture/optimizer and
unchanged training source/configuration are required. No GPU or NumPy RNG
support, no claim of recovery across library versions or power failure.
Do not load untrusted checkpoints.

Two independent seeds, fresh 24-wide UnifiedSequence, round-robin language,
semantic, memory and correction tasks, each 24-step uninterrupted reference
and 9+15-step resumed run. Actual 96 optimizer updates (48 matched pairs),
same random samples and RNG-dependent loss scaling. All losses and parameters
match bit-for-bit. The code held BPB is logged; this is recovery validation,
not a capability benchmark. Local temporary snapshots are deleted after the
comparison; the repository contains the reproducible experiment and raw
curves, not RNG snapshots.

    PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.sequence_resume.run
    PYTHONPATH=src:. pytest tests/test_sequence_checkpoint.py

Independent review identified that mismatched optimizer type or parameter
order could silently misrestore state or alter model parameters on failure.
The final implementation binds optimizer class and named parameter order,
validates RNG states before restoration and rolls back model/optimizer on
load exceptions. The negative tests reject wrong optimizer type/order
without changing model tensors. Reproduced the successful 96-update experiment
after this correction (development rerun not counted as extra research updates).
