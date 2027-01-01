# Unknown-depth retained-pair stopping

Previous Core learned stop-aware accuracy was zero at 12 hops; retained-pair
attention without learned stopping solved known-depth synthetic chains. This
experiment isolates whether a tiny learned head can recognize explicit
self-loop terminals without externally supplied depth, using the same
retained-pair memory and read temperature (24) in all learned arms.

Each of 3 independently random, frozen 256×24 normalized embedding tables
(seed 13/29/47) trains two 2-parameter linear heads from scratch on identical
160 batches of 48 examples (balanced terminal and nonterminal, depths 1–12).
One head receives the attention mass assigned to the current node; the
capacity-matched ablation receives only maximal attention mass. Both train
with Adam and binary cross entropy. This is explicit supervised terminal
recognition, not autonomous discovery of termination rules. 960 actual
parameter updates; no pretrained weights or paid compute.

Evaluation independently samples 48 graphs per depth (1,7,16,32,64,96) per
seed. The typed relation is supplied, graph edges are fully available apart
from the deliberately missing terminal edge. For each graph the terminal
self-loop is either present, replaced by a return-to-start cycle, or removed.
Stopping heads receive no depth or true endpoint. All rollouts cap at 128
decisions. Valid success requires correct endpoint AND exact hop count;
invalid success means abstention, for which both reason and hop count are
recorded. 2,592 condition-worlds; 10,368 paired arm-worlds. Cycle and missing
variants reuse the complete graph tape for paired comparison.

| Arm | valid endpoint+depth | cycle abstain | missing abstain |
|---|---:|---:|---:|
| Learned self-mass | 864/864 | 864/864 (all horizon) | 735/864 |
| Learned peak-mass | 0/864 | 0/864 | 0/864 |
| Self-mass + exact guards | 864/864 | 864/864 (cycle) | 864/864 (missing) |
| Exact guarded key traversal | 864/864 | 864/864 | 864/864 |

At each depth 16–96, learned self-mass succeeds 144/144. On missing keys
the unguarded head falsely emits answers 129/864, exposing absent-key soft
attention hallucinations. Explicit presence and visited-node guards prevent
these and stop cyclic trajectories in mean 37 instead of 128 hops, but they
are supplied deterministic structure, not learned self-diagnosis. Exact-key
baseline is equally accurate under identical retained-pair information.
Compared with the previous matrix study, neither model state nor data or
training compute match, so no cross-study speedup/accuracy ratio is claimed.
Each world stores 32*(depth+1) bytes of int64 pairs (missing case one fewer
pair), separate 128 Boolean visited flags, plus current node and counters;
attention also needs a shared 24,576-byte FP32 embedding table and transient
read tensors. The exact baseline does not require embeddings. No latency or
FLOP superiority claimed. Keep the learned head and guards opt-in.

Reproduce:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python experiments/long_chain_next/run.py
PYTHONPATH=src:. python -m pytest tests/test_long_chain_next.py
```
