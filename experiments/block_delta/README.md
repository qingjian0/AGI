# Triangular block delta evaluation (opt-in, no new parameters)

Ordered delta memory is written as S_i = S_(i-1) + k_i^T r_i,
where the row residual r_i = beta_i(v_i - k_i S_(i-1)). Expand the
state in terms of residuals within a block starting at S_0:

    r_i + beta_i sum_(j<i) (k_i k_j^T) r_j = beta_i(v_i - k_i S_0).

With K the matrix of row keys and G = K K^T, this is the unit
lower triangular system (I + strictlyLower(diag(beta) G)) R
= diag(beta)(V-K S_0). The result is S_end = S_0 + K^T R.
Unit diagonal makes this algebraically invertible without assuming
orthogonal keys or constant rates. Additive mode uses R=diag(beta)V.
Batched PyTorch triangular solve avoids one Python kernel sequence per
write; gradients follow from the differentiable solve. The computation
is algebraically equivalent, not bitwise identical in floating point.

Block size b bounds working Gram storage to O(B b²) for batch size B
and evaluation state storage to O(B D V); training autograd retains
block intermediates. Work per T observations is O(B T (D V + b(D+V)))
versus O(B T D V) serial; this buys vectorization, not asymptotically
less arithmetic. Too large a block can eliminate any speed advantage.
The default Core remains unchanged. This study uses normalized learned
embedding keys, sigmoid rates and FP32/FP64, not arbitrary unstable keys
or reduced precision. It does not prove numerical equivalence under
BF16, CUDA, arbitrary precision, or long-term learning outcomes.

## Validation and timing

8 actual tests cover additive/delta modes, block lengths 1/7/32,
nonzero initial memory, invalid masked IDs, exact empty state identity,
invalid input, FP64 output and parameter/carry gradient equivalence,
chunking, and saturation/repeated keys. CPU timing uses identical
parameters, paired sequences and masks in both paths; batch=4,
three seeds, one Torch thread, FP32. Median of three elapsed times
after one warmup per configuration; training times include backward
and zero_grad, but do not include an optimizer step. Other concurrent
research tasks share CPU; speedups are noisy observations on this host,
not a hardware-independent speed guarantee. No training updates or
claims of changed cognition; this accelerates the same mathematical
operation. 

Across the 84 measured rows (3 seeds × 7 context/mode conditions × 4 block
sizes), maximum FP32 state discrepancy was 2.98e-7 and maximum
parameter-gradient discrepancy was 9.32e-10. Selected medians across the
three seeds (block size chosen post hoc for each case):

| Width | Length | Path | Block | Median speedup |
|---:|---:|---|---:|---:|
|24|64|forward|64|5.32×|
|24|512|forward|32|6.45×|
|24|2048|forward|32|6.52×|
|24|8192|forward|64|8.63×|
|64|2048|forward|32|8.57×|
|24|512|forward+backward|128|8.81×|
|24|2048|forward+backward|128|13.28×|

Maximum individual speedup 23.51× is not a robust aggregate. Block size
16 at length 2048 in training achieved only 2.99×; these are CPU timings
with shared-host noise. The result does not establish 100× acceleration.
For fixed block size 32 the medians at 8192 forward and 2048 backward
are 6.90× and 5.07× respectively.

Reproduce:
    PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/block_delta/run.py
    PYTHONPATH=src python -m pytest tests/test_block_delta.py
