# Same-parameter causal writer routing, mixed-memory stress

Prior AutoWriter derives a single route from the complete input sequence.
That is suitable for an episode-level memory query but not causally stable
streaming writes. This study compares three equally sized trainable models
using the same writer bank, encoder, task heads, 30,899 parameters, and
24x24 FP32 active associative matrix (2304 bytes). Whole replicates the
global mean at every step to match router MLP evaluation count; prefix uses
a cumulative mean, local only the current pair. No task ID enters the
router. Task heads and target generation still depend on supplied tasks.
Prefix streaming additionally needs 200 bytes (48 FP32 sum values and one
int64 count) in the production carry; this is not equal total memory.

Three fresh seeds (53,67,79), 75 Adam updates per arm, batch 32 per task,
675 updates total in the final study. Every arm receives identical training
examples, initialized from the same seed, with real Python bytes from
state.py and synthetic graph and rule tasks. No claim of exact hardware
FLOP or time match; routing inputs differ. One-hop evaluation on 256 held
six-edge-chain worlds per seed includes 0,16,48 randomly interleaved
unrelated keys excluded from the graph input key set; identical worlds
across methods. Held cognition.py code windows of 10/32/64 bytes, 512 per
seed and width. Both code files share the same repository.

| Mean over three seeds | Whole | Prefix | Local |
|---|---:|---:|---:|
| Capacity.py BPB | 3.4952 | 3.5546 | 3.7782 |
| Cognition.py BPB 10 | 4.1556 | 4.2137 | 4.5202 |
| Cognition.py BPB 32 | 4.1244 | 4.2814 | 4.8438 |
| Cognition.py BPB 64 | 4.1508 | 4.2734 | 4.8065 |
| Graph depth 3, /1536 | 950 | 914 | 853 |
| Graph depth 6, /1536 | 473 | 448 | 397 |
| Graph depth 12, /1536 | 14 | 20 | 17 |
| One-hop no distractors, /768 | 706 | 703 | 685 |
| One-hop 16 distractors, /768 | 544 | 547 | 550 |
| One-hop 48 distractors, /768 | 297 | 306 | 328 |
| Max future route change (per-seed max averaged) | .67586 | 0 | 0 |

Local routing improved the high-interference one-hop panel across all
three seeds, at the expense of clean and long-context predictions. Prefix
routing preserves more clean ability than local while preventing changes
in past write decisions caused by future inputs. Neither beats whole on
all metrics; do not promote either on the basis of these results.

The vectorized prefix reference in model.py is not the production carry
implementation. An independent FP64 check across 3 seeds, 2 widths and
3 streams per condition loaded identical parameters into the package
CausalWriter: max state discrepancy 8.33e-17, max router gradient discrepancy
2.22e-16. This verifies the complete unmasked episode, not the performance
of the streaming implementation on GPU or variable masks.

Reproduce with CPU training dependencies:
```
PYTHONPATH=src:. OMP_NUM_THREADS=1 python experiments/writer_capacity_next/run.py
PYTHONPATH=src:. python -m pytest tests/test_writer_capacity_next.py
```
