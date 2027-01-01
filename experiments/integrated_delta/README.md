# Integrated exact BlockDeltaCore Adam-step comparison

The opt-in block recurrence from `agi_ai.block_delta.BlockDeltaCore` is
actually substituted into the **same Core** for all three heads (byte,
typed graph edge/stop, and rule). This tests total model optimization
steps, rather than just timing the memory kernel.

Three seeds (13, 29, 47); three context/graph-depth settings; equal
28,970 trainable parameters, width 24, 2,304-byte matrix per item
(FP32, excludes training activations/optimizer). Serial and block
start from exactly the same state_dict. Block size fixed 32 across
all settings (not selected against results). The two models receive
the same generated batches in the same order. Each update sums byte,
graph endpoint/stop and rule cross entropy/BCE losses, performs
zero_grad, backward and Adam step at learning rate .003. CPU single
PyTorch thread; both arms timed in alternating order on shared
compute (other jobs may contend); data generation and held
evaluation are excluded. No external pretrained weights.
24 actual parameter updates per arm, 9 paired conditions,
**432 actual Adam updates total**, batch 8 each head. Byte examples
are real repository source windows from state.py; held windows from
capacity.py. Both are code from the same repo, not a claim of
out-of-domain language ability. Graph and rule examples are
synthetic known-family tasks. Graph labels are one-step transitions
and stop labels, not autonomous 48-hop success.

| Byte context | Graph depth | Median cumulative full-step speedup |
|---:|---:|---:|
| 32 | 3 | 1.562x |
| 256 | 12 | 3.497x |
| 1024 | 48 | 4.599x |

Ratios use sum of actual step times per seed, median across three
seeds. Per-arm losses and raw per-step times are saved. Maximum
absolute per-step total loss difference 9.537e-7; maximum learned
parameter discrepancy after 24 steps 2.039e-5. Max held-byte BPB
difference 2.150e-7. All 9 conditions have exactly the same held
correct counts for byte, graph next node, stop and rule heads.
Held sample size is 64 per head per arm/condition. Seed-13 1024
checkpoints for both arms were loaded and reproduced the exact
saved evaluation dictionaries. FP64 unit test verifies matching
gradients and actual Adam step on joint losses. This confirms
numerical and quality parity under a short deterministic comparison;
it does not establish convergence parity or superiority on long
training. No 1000x overall claim, no default change.

Reproduce using CPU training dependencies:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.integrated_delta.run
PYTHONPATH=src python -m pytest tests/test_integrated_delta.py
```
