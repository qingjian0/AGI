# 15/24 — shared Core transfer and gradient conflict

Reference source/data HEAD 9e62542acad41233694bab2e78849e8f4924d5f6. Three seeds, width 24, 28,970 parameters, batch 32; nine paired arms per seed. Byte/graph/rule single-task each at same exposure (100 updates) or same total task-example budget (300 updates). Joint and projected run 100 Adam updates, alternating runs 300; all three see exactly 3,200 samples of each task. Graph cross-entropy and halt loss averaged. Per-task samples and initialization pinned across arms. Projection of negatively aligned task gradients on shared embedding/write/score parameters only, private heads averaged unchanged; fixed order, not a global guarantee. Time, task examples, and Adam steps differ; not matched FLOPs. Test rule/graph family remains human-constructed, and byte tests use overlapping windows from same repository. The held-out byte sources use pinned bytes even after edits to state.py.

```
git fetch origin 9e62542acad41233694bab2e78849e8f4924d5f6
PYTHONPATH=src python experiments/transfer_core/run.py --weights-dir /tmp/core-transfer-weights
PYTHONPATH=src python -m pytest tests/test_transfer_core.py
```

5,100 Adam updates and 201,600 task examples per complete 27-arm run. Agent and parent independently executed; parent used the state carry fix with unchanged default valid-stream behavior. Parent results and logs retained, seed-zero weights for four main arms compressed as NumPy archives. Load using `m.load_state_dict({k: torch.from_numpy(v) for k,v in np.load(path).items()})`.

| Arm | capacity.py BPB | raw_numeric.py BPB | graph3 correct/512 | rule correct/1024 |
|---|---:|---:|---:|---:|
| byte same exposure | 3.2731 | 4.5952 | — | — |
| graph same exposure | — | — | 199.67 | — |
| rule same exposure | — | — | — | 1023.67 |
| joint | 3.6629 | 5.1766 | 188.33 | 1023.33 |
| gradient projection | 3.9029 | 5.5159 | 194.00 | 1023.67 |
| alternating | 3.5218 | 4.9762 | 179.67 | 1024 |
| graph total budget | — | — | 395.00 | — |

Mean joint gradient cosine byte/graph −0.7531 (94.67% negative), byte/rule −0.1747, graph/rule +0.2032. Projection made byte BPB worse than joint in ALL seeds; alternation softened but did not remove interference. No positive-transfer demonstration or promotion. Timing is CPU and not controlled for contention. Graph/rule untrained-head scores are not cross-task transfer evidence. Next compare shared writer vs partitioned writer with matched parameter/compute budget, different data sources and independent task families.
