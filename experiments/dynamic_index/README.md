# Exact mutable pointer powers under overwrite

Static pointer doubling can be fast after construction, but frequent overwrite
invalidates the old table. This experiment tests an optional mutable index for
a **supplied compact finite integer key domain**. It has no learned similarity,
semantic retrieval, or automatic key/relationship discovery.

For base edge f and level k, cache J(x,k)=f^(2^k)(x). A non-base entry depends
on at most two level-(k-1) entries: J(x,k-1) and J(J(x,k-1),k-1).
A reverse dependency map invalidates all cached transitive users of a changed
base edge. Missing edges propagate -1, including previously missing nodes that
become observed later. Cyclic paths are valid for fixed-hop endpoint queries;
the separate terminal walk reports missing, non-self cycle, or horizon
explicitly and regards a self-edge as terminal before traversing it.

A 512-entry capped variant clears its cache and permanently switches to exact
vectorized direct traversal on saturation. This bounds retained cached entries
and their dependency links; it is not a byte-level hard memory limit or a
sophisticated adaptive eviction policy. No semantic or cognitive capability
is claimed.

## Protocol

Three seeds (13, 29, 47); 4096 and 65536 nodes; 16 interleaved write/query
rounds per condition, 32 queries per round, alternating 512/4096 hops.
Local workload: disjoint 32-node cycles, writes to eight random cold-domain
keys per round, queries in a separate unchanged hot cycle. Churn workload:
one long ring, toggle one hot-path edge between original and missing each
round. Matched writes, queries and hop counts for all four arms. Dense direct
is vectorized NumPy pointer gathering. Strong static baseline rebuilds dense
powers lazily once per write round, not per query. Dynamic uses exact cache
reuse. Construction, update and query all charged. 6144 endpoint comparisons
per method, all exact. No optimization updates or GPU used. Timings are from
a shared CPU with concurrent research and should be regarded as indicative,
not universal. Tables show median across the three seeds:

| nodes, workload | dense direct total s | static rebuild total s | uncapped total s | capped total s |
|---|---:|---:|---:|---:|
| 4096 local | .012558 | .001909 | .003748 | .003476 |
| 4096 churn | .010967 | .001618 | .147762 | .033053 |
| 65536 local | .014389 | .050430 | .003480 | .003047 |
| 65536 churn | .018606 | .030916 | .141168 | .029675 |

65536-node local workload capped index 4.72x faster than dense direct and
16.55x faster than static rebuild including all construction and writes.
At 4096 nodes static rebuild is faster. With churn, uncapped is substantially
slower and much larger; capped falls back in all seeds and remains slower than
direct. 65536-node final retained bytes: dense ndarray payload 524296, static
array payload 5242960, capped local Python+array retained estimate 801724;
uncapped churn 20315280 vs capped churn 525288. Python estimate recursively
counts objects once (including ndarray payload) and ndarray-only comparisons
omit small Python metadata; neither measure includes transient peak process RAM.
The hard entry-count limit is 512, not the final number of bytes. No default
promotion and no 1000x claim. Useful only where locality and cost amortization
hold; explicit direct and static alternatives remain important.

Reproduce:
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.dynamic_index.run
PYTHONPATH=src python -m pytest tests/test_dynamic_index.py
```
