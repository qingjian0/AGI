# Adam checkpoint integrity (CPU)

The existing version-1 loader checked model tensor shapes and optimizer
parameter ordering but PyTorch AdamW accepts a wrong-shaped exp_avg during
load_state_dict. We reproduced acceptance followed by a RuntimeError at the
next optimizer step on the inherited longer_real_training/809_cooldown.npz
weights (SHA-256 in results.json). The loader now validates initialized
Adam/AdamW step, moment keys, shapes, dtype and finite values, inside the
existing rollback transaction; Adam AMSGrad additionally requires max_exp_avg_sq.
The saver rejects malformed moments before publishing. Distinct named Python
Random objects are required to prevent aliased data streams silently changing
sampling on restart; Boolean cursor values are rejected.

Actual free CPU experiment: two seeds (11301 and 11302) and each two matched
16-update arms, alternating real-code byte training and memory batches with
explicit stochastic weights. 64 completed updates and one deliberate rejected
optimizer attempt. Both interrupted runs save after seven updates, restore a
fresh model/optimizer/RNG and continue for nine. Loss sequence, final model
weights, and Adam/AMSGrad moments are bit-identical to uninterrupted controls.
Malformed Adam exp_avg was accepted by native PyTorch then failed at step;
new loader rejects immediately with ValueError. Six corruption variants
(shape, missing state, NaN, negative second moment, noninteger step, missing AMSGrad maximum) are
covered by rollback tests for model, optimizer, Torch/Python/data RNGs.
Alias and Boolean-cursor rejection are also tested. Nine checkpoint tests pass.

Reproduce: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.checkpoint_integrity.run`
and `pytest tests/test_sequence_checkpoint.py`. Actual logs and JSON included.
No new weights stored because this is an engineering verification, not a
promoted cognitive model. No GPU, distributed or cross-version determinism
claim, no general optimizer-schema validation outside exact Adam/AdamW classes.
Timing is incidental and not a speed benchmark.
