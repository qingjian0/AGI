# Equal active dimension comparison

Run `PYTHONPATH=src:. python experiments/equal_active/run.py --seeds 5 --steps 100 --weights-dir experiments/equal_active/weights`.

The full Core uses 24 × 24 state. Fixed and routed variants both use
12 × 12 active state, with the same parameter count (28,970). Fixed uses
the same coordinate selection for all tasks. Routed selects coordinates
using the known task ID. The selections can overlap in embedding space.
No route is learned. Three single-task and one joint arm are run per
mode and seed, using paired samples. Results are in results.json.

| Joint, mean of five seeds | Full | Fixed | Routed |
|---|---:|---:|---:|
| Byte BPB ↓ | 3.7180 | 3.6592 | 3.6821 |
| Graph depth 3 ↑ | 40.74% | 20.00% | 21.09% |
| Graph depth 6 ↑ | 14.57% | 1.76% | 1.80% |
| Rule ↑ | 99.67% | 99.75% | 98.65% |

The reduced dimension explains much of the previous graph loss.
Routing did not recover full-width performance. The writer gradient
cosines are measured on shared write/score parameters at ten steps.
These are diagnostic measurements, not causal proof.
