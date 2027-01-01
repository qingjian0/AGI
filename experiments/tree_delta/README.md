# Batched affine tree recurrence in actual Adam steps

For a delta block, solve the same unit lower triangular system as
BlockDeltaCore, but with the two right-hand sides simultaneously:
X = L^-1 beta K, Y = L^-1 beta V. Its affine transition is
A = I - K^T X, B = K^T Y. Ordered composition of adjacent maps is
(A2 A1, A2 B1 + B2). Batch local block solves and reduce the maps
in an ordered binary tree. This is exact algebraically, but changes
floating-point reduction order. Group size capped at 32 blocks
(block size 32), so the local Gram allocation is bounded independent
of stream length. At <=128 writes use existing BlockDeltaCore;
additive mode uses a batched matrix product for longer contexts.
The full training graph can still scale in length because no truncation
or activation checkpointing is performed. No parameter changes.

Compared with the already accelerated BlockDeltaCore (not slow serial),
same width24, 28,970 trainable parameters and 2,304-byte persistent matrix
per item, identical three real/synthetic heads and data generator from
the integrated_delta benchmark. Byte train file state.py, held code
capacity.py; synthetic graph edge/stop and rule labels. Three seeds,
contexts 256,1024,4096 (graph depth 12,48,48), batch8, each arm gets
one untimed real Adam warmup and 12 timed Adam steps: 216 timed +
18 warmup = 234 actual optimizer steps. Alternate order, single
CPU thread, data loading and evaluation outside timer. Other shared
jobs may contend. No claim of independent-domain semantics.

| Byte Context | Median paired full-update ratio (block/tree) |
|---:|---:|
| 256 | 0.960x |
| 1024 | 1.154x |
| 4096 | 1.869x |

All nine held panels (32 samples per head) had identical correct
counts across four heads. Max held byte BPB difference 5.1595e-7,
maximum timed loss discrepancy 1.9074e-6 and maximum parameter
difference 1.8954e-5. FP64 mask/invalid-padding/carry/gradient
regression and additive path tested. No long-run convergence claim.
No default promotion: short sequences are slower/noisy, large
sequences faster at extra memory.

Separate fresh processes in each mode, only context4096, batch8,
2 warmups +1 observed Adam step (6 actual additional steps total):
block process maxRSS 375256 KiB, tree 394008 KiB (+5.0%);
autograd saved logical byte sum 45,633,648 vs 62,016,880 (+35.9%,
can double-count aliased storage, not a peak). These process peaks
include interpreter/PyTorch/model/data overhead; not a per-layer
allocator peak. Group cap limits local working matrix, not backward
saved tensors across groups. No extrapolation to GPU.

Reproduce:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.tree_delta.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.tree_delta.run --memory block
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.tree_delta.run --memory tree
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest tests/test_tree_delta.py
```
