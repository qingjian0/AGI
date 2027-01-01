# 15/24 — partition writer gates without extra parameters or state

Reference ff3e725 (pinned input files with Git object extraction; shallow clone
may need `git fetch origin ff3e725ad9c1e2cedd546437ec5cd68c48e27c04`).
Re-use current Core embeddings, graph, rules and language tasks. Compare
original Core (28,970 neural parameters), three same-initialized writer/scorer
copies with averaged gates, and task-routed one of the same three copies.
Both triple-writer models have 29,558 parameters, 882 writer parameters,
6,144 embedding parameters and one 2,304-byte matrix/episode. All three gate
outputs computed in both forward paths. Backward execution/time can differ;
not exactly matched FLOPs. Partition uses supplied task identity, not learned
routing. Prototype does not replace Core/RelationState streaming interface.

Three new seeds 13/29/47, 27 arms, 4,500 updates, 201,600 task examples. Single-task
same-exposure/total-exposure controls, matching initialization and per-task
sample sequence. Same-exposure byte and graph controls are stronger than
untrained heads. Holdouts capacity.py and raw_numeric.py from same repository
with overlapping windows, no independent semantic guarantee.

```
PYTHONPATH=src python experiments/partition_transfer/run.py --weights-dir /tmp/part
PYTHONPATH=src python -m pytest tests/test_partition_transfer.py
```

| Metric | Avg shared gate | Hard partition | Same exposure single task |
|---|---:|---:|---:|
| capacity BPB | 3.709016 | 3.374852 | 3.370800 |
| raw_numeric BPB | 4.840871 | 4.451989 | 4.447146 |
| graph3 /512 | 245.00 | 290.33 | 287.00 |
| graph6 /512 | 106.67 | 124.33 | 130.33 |
| graph12 /512 | 5.00 | 2.67 | 4.33 |
| rule /1024 | 1023.33 | 1024 | 1024 |

Partition improves byte BPB on both heldouts in every seed, but loses to the
single-task byte control in all seeds; depth12 regresses. Total-budget graph
single reaches 393.67/512 at depth3 and 214 at depth6. Thus partial mitigation
of interference, not positive knowledge transfer or an optimal architecture.
No default promotion. Seed13 three joint-arm checkpoints are saved as NPZ;
restore using PartitionCore(24, route) or Core(24) according to filename.
`model.task` must be assigned consistently during evaluation.
