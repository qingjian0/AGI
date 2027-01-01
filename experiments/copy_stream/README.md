# Exact streaming of learned copy state

The earlier learned pointer improved held answer ranking, but full-prefix
generation repeated the recurrent and pointer forward passes. This candidate
keeps the exact same parameters and observed prefix keys. It supports the
existing causal-session interface including fork, ragged rows, stop, and
explicit detach. No gold answer bytes are injected into the generation state.

Reproduce with CPU PyTorch and NumPy:

    PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.copy_stream.run
    PYTHONPATH=src:. pytest tests/test_copy_stream.py

The inherited copy31 checkpoint SHA256 is in results.json. Three held API
families with 24 new paired calls; fixed 24-byte output limit, same decoding
policy, including prompt ingestion. The incremental and full-prefix output
bytes matched on all 48 batch-conditions. Both methods had zero exact answers
on both panels. Approximate CPU speedup 3.09x and 3.27x in a single concurrent
timing run; no accuracy improvement, no neural updates. FP64 masked/chunked
forward and gradient regressions test the mathematical equivalence. Retained
pointer bytes grow as 132 bytes per observed byte (31 FP32 key values + one
int64 byte ID), plus base state, Python/tensor overhead and temporaries.
No peak memory or GPU claim. No default-model promotion.
