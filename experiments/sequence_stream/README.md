# Carry the unified model's actual state across input chunks
Run `PYTHONPATH=src:. python -m experiments.sequence_stream.run`.
The experiment carries the trained recurrent and associative state across
contiguous 4,096-byte held CPython source passages. It uses existing weights,
without new gradient training or any external answer computation. Compare
the same weights with state reset every chunk and a full-context reference.
This is a state continuity test, not demonstration of long-context semantic
recall. State bytes exclude model weights, input, output, and intermediate
workspace; no measured peak-memory or theoretical capacity claim is made.
Source-separated files may contain small or repeated text from training.

Measured at chunk size 32: mean held BPB GRU 4.21106 reset -> 4.17051
continuous and delta 4.26895 -> 4.19864. At 128 and 512 the gains are smaller.
Across the 18 panels streaming logits match full-context logits exactly as
recorded. State per row is 256 bytes (GRU) or 4,224 bytes (delta, FP32,
width 32) independent of processed length; this excludes all other memory.
Not all file/chunk pairs improve, and actual retrieval capacity is unproven.
