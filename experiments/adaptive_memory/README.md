# Learn episode-conditioned memory from support examples

Research directions 02, 04, 05. CPU NumPy experiment, 5 seeds, 600 updates per seed/arm, 128 episodes/update. The three from-scratch 25-parameter models total 9,000 updates. Each world has six addresses and two distinct competing values per address; hidden earliest/latest rule is shared across support and query. Three labeled support examples, one query. Query target never enters the inference gate. Exact raw-byte equality masks addresses; ordered slot parameters and two heads are priors. No supplied rule ID, no explicit engineered age scalar. Model stores all 12 records; this is not a compressed persistent memory.

Reproduce from repo root with train extra:
```
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python experiments/adaptive_memory/run.py > /tmp/adaptive_memory.json
PYTHONPATH=src python -m pytest tests/test_adaptive_memory.py
```

Held-codebook aggregate correct / 10,240:
| Support flip rate | Learned (clean train) | Exact recent | Majority analytic |
|---|---:|---:|---:|
| 0 | 10166 | 5077 | 10240 |
| .2 | 8581 | 5077 | 9221 |
| .4 | 6306 | 5077 | 6654 |

A matched 20%-corruption training arm degraded (see results.json); one seed collapsed. No-demo ablation has less information (5071/10240); fixed latest 5077/10240. Existing frozen Core (9e62542 checkpoint, direct lookup, no support interface) diagnostic 5027/10240 versus task truth, 10129/10240 agrees exact recent. Learned clean model fails to exceed strongest same-support analytic baseline. **No promotion.** Codebook partitions are paired permutations of the same worlds, not independent replication or autonomous semantic discovery. All accuracy pertains to fixed-size, distinct values and exactly two writes. Output takes highest-probability record, not a general aggregated byte distribution. Gradient, no-leak and equivariance tests verify mechanism only. Preserve the negative high-noise outcome.
