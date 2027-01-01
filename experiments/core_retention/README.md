# Matched replay schedule on the shared Core

After the earlier negative-transfer result, ask whether limited replay of *actual* old examples protects the existing Core during adaptation to a held-symbol two-hop cycle. This is an opt-in training schedule, not a new model or inference path.

## Protocol

- Source commit and file SHA-256s are in results.json. CPU, randomly initialized 28,970-parameter Core, width 24 (2,304-byte per-episode matrix).
- Seeds 13, 29, 47: 60 common warm Adam updates (batch 32 each for bytes from state.py, typed graph, partial rule). Freeze a subset of 12 warm batches per old task. No evaluation data or fresh labels enter replay.
- 84 target batches use random eight-symbol cycles from IDs 128–255, depth two with shuffled relation pairs. Target-only controls receive either 84 equal-target steps or 120 equal-optimizer-step updates.
- Replay arms each see identical 84 target and 36 old batches (12 each for byte, graph, rule), same ordering within each task, same optimizer initialization. Only replay timing varies: before, after or evenly interleaved. 142,848 bytes of raw replay tensor payload (excludes allocator/metadata overhead); baseline needs none. The batch/optimizer budget is matched, not identical FLOPs across tasks.
- Independent sampled held-out code files capacity.py and raw_numeric.py (distinct files from state.py, not independent repositories), independent graph/rule worlds, and 512 new cycles per depth/seed. Depth-two held data is novel within the same model family; depths 4 and 6 are extrapolation. Exact direct lookup solves all fully observed cycles, as established in core_relation.
- Total 1,872 optimizer updates including 180 shared warm updates; 15 post-warm runs. Seed 13 target120 and interleaved weights saved and reloaded with identical evaluation dictionaries.

## Results (three seed means)

| Arm | Code BPB | Additional file BPB | Old rule % | Old graph depth3 % | New depth2 % | New depth6 % |
|---|---:|---:|---:|---:|---:|---:|
| Warm | 4.3176 | 5.3780 | 98.83 | 23.83 | 95.57 | 50.91 |
| target84 | 6.0970 | 7.2797 | 87.96 | 26.30 | 98.24 | 93.36 |
| target120 | 6.1277 | 7.2705 | 87.34 | 25.91 | 98.83 | 94.60 |
| before | 6.0551 | 7.3945 | 94.21 | 48.50 | 98.57 | 93.88 |
| after | 5.0245 | 6.4081 | 98.40 | 47.14 | 98.24 | 93.82 |
| interleaved | 5.1618 | 6.5034 | 98.96 | 48.76 | 98.31 | 93.75 |

Replay late or interleaved improves both held-file BPBs against both target-only controls on every seed. Late replay has the lowest mean BPB but interleaving retains rule slightly better. Neither retains initial code BPB, and both trail equal-total target-only depth-six accuracy. Old graph metrics remain unstable (one weak warm seed); absolute long graph depth 12 remains under 1%. Early replay loses the benefits by the end of adaptation; additional code BPB even worsens relative to target controls. Thus timing matters but there is no full retention or positive transfer claim, and no promotion to the default training mechanism. Small CPU study, limited synthetic relation family and code sources; further independent domains required.

## Reproduce

From repository root with training/dev dependencies installed:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/core_retention/run.py --output /tmp/core_retention
PYTHONPATH=src python -m pytest -q tests/test_core_retention.py
```
