# Core relation transfer (15/24)
Pinned source HEAD 7e6f416328bcaf1d7cbb23b0ec088502a12596fd.
A follow-up to isolated relation-transfer positive evidence, testing the
actual shared Core rather than a separate learned pair engine. Uses existing
embedding, writer/scorer and soft multi-step lookup, with no added parameters,
state matrices, task tags or answer input. Width24 Core (28,970 parameters),
2304-byte recurrent matrix per episode; model weights and work buffers not
included in state bytes. Every arm starts from same 60-step joint warm-start
on byte, graph and rule tasks. Seed 13/29/47, 32 episodes/update. Source
episode: random 8-symbol cycle drawn from IDs0–127, shuffled support pairs,
one-hop query. Target: cycle from IDs128–255, two-hop query. Held vocabulary
relative to source episodes only; warm Core sees both halves. Source labels
are either related or batch-shuffled (unrelated corruption diagnostic,
not a fully learned unrelated task). Source optimization is reset before
target. Related/unrelated see 90 source updates + 30 target, fresh sees
30 target, matched total sees 120 target. Every arm consumes exactly the same
first30 target batches; same parameter/total exposures for related/unrelated/
matched target, not matched FLOPs because depth differs. Actual 1350 Adam
updates including 180 shared warm updates across 3 seeds. No external
pretrained models. Full mapping supplied, depth supplied; exact table control
uses 256 bytes uint8 payload (implementation long tensor uses 2048 B).
All 24 distinct seed/codebook/depth exact-table panels score 512/512.

| Arm | High-half d2 | d4 | d6 | Existing code BPB |
|---|---:|---:|---:|---:|
| fresh | 97.786% | 94.661% | 90.690% | 5.5723 |
| related | 96.875% | 92.318% | 88.151% | 5.8008 |
| unrelated | 91.536% | 78.385% | 63.802% | 4.5092 |
| matched-target | 98.828% | 97.526% | 95.117% | 5.6503 |

Warm BPB4.0582; target-only adaptation degrades the previously learned byte
task. Related transfer fails the strong fresh/total-budget baselines for
multi-hop, does not establish positive transfer on Core. Old rule and exact
graph/stop results in raw data. These synthetic cycles permit direct-table
solution; no autonomous rule discovery or semantic proof. Existing default
Core unchanged, opt-in integration API only. Reproduce from pinned source
tree with this experiment files added; core.train/evaluate use state.py
SHA256 d4ba39484e68548cfe0c8c07408550fe0becbd38808398d5ef647b4e62023f44
and capacity.py SHA256 79f74306e1835b77bc2c74c7e4ac13f1672031012c3a14a514db2570f66a9f3b.
Output includes seed13 checkpoints related and matched_target.
```
PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/core_relation/run.py --output /tmp/core-relation
PYTHONPATH=src python -m pytest tests/test_core_relation.py
```
