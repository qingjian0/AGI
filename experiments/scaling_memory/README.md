# Exact sparse associative memory and static endpoint acceleration

This opt-in module extends the retained-pair exact latest-write reference in
`pair_memory.py`, not Core's learned memory. It targets long-chain queries
when the supplied graph has discrete keys and the endpoint depth is known.
It cannot generalize by similarity or infer a missing edge.

A stable sort of the write history retains the final value for every key.
The snapshot uses two int64 arrays, 16 bytes per distinct key, no matter how
many times a key was overwritten. Reads use binary search, O(log n) per
query. Batch update merges a new write batch and sorts it with the prior
snapshot; this is **not** O(1) online insertion. Dense tables are stronger
for bounded contiguous ID domains; the sparse index avoids allocating
storage proportional to the maximum ID when the IDs are widely separated.

For repeated fixed-depth endpoint queries, coordinate-compress the union
of keys and values, assign an absorbing missing index, and store powers
of the successor map: J_0(i)=f(i), J_(j+1)(i)=J_j(J_j(i)). Induction gives
J_j(i)=f^(2^j)(i), so an endpoint of known depth h uses at most
popcount(h) gathers. The construction costs O((n+m) log H) time and
storage after coordinate compression; each query costs O(log(n+m)+log H).
Here n and m count distinct keys and terminal values, H is max depth.
Missing states remain missing; a terminal value is a valid one-step endpoint
but cannot supply another edge. The index is static; changing an edge
requires rebuilding it. The entire index size and construction time are
reported separately from query time.

Protocol: 3 seeds, 4096 and 65536 distinct keys, four writes per key on
average, bounded dense and high-ID sparse cases. The final mapping is a
permutation cycle; all evaluations compare 1024 endpoints to an analytic
cycle reference, for 64, 1024 and 4096 hops. One-hop tests also compare
256 queries to vectorized exact retained-pair scan, including a dictionary-
equivalent latest-write rule. Bounded IDs have a vectorized dense-table
reference with last-write semantics; dense allocation is not attempted
for the high-ID sparse domain. These are static synthetic graphs. This
study does not count optimizer steps, prove autonomous memory, or equate a
path endpoint with general reasoning. Arrays' payload bytes exclude
Python object overhead, sort scratch space and allocator effects. Timings
include separate index construction, not just query speed; gains are
machine-dependent and depend on amortization across repeated queries.

Reproduce: `PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/scaling_memory/run.py`.
Run tests: `PYTHONPATH=src python -m pytest tests/test_scaling_memory.py`.

## Measured CPU findings

All 36 size/domain/seed/depth conditions yielded 1024/1024 correct
endpoints for sparse iteration and jump methods (36,864 each); dense direct
was tested only on bounded-domain panels (18,432 endpoints). At 4,096 keys,
retained writes occupy 262,144 bytes, sparse latest state 65,536 bytes,
and static jump index 458,856 bytes. At 65,536 keys these are
4,194,304 / 1,048,576 / 7,340,136 bytes respectively. These are alternative
representations; retaining both sparse and jump structures adds their
payloads. At width of the high-ID domain, allocating a dense direct table
is not practical. Exact one-hop sparse read is over 300x faster than
per-query retained-pair scan in these panels, but dense direct read is
faster than sparse read where dense allocation is practical. This is an
algorithmic improvement over a scan, not a universal 100x improvement.

At 4,096 keys in sparse high-ID cases and 4,096 hops, measured mean
sparse iterative endpoint time is 1.626 s vs jump query 0.000168 s,
and the mean paired speedup including both builds is 279.29x.
At 65,536 keys the corresponding inclusive speedup falls to 12.25x.
These comparisons deliberately expose the cost of repeated search;
they do not establish superiority over the strongest direct mapping.

We therefore added a stronger compact exact-table control
(`strong_reference.py`) that resolves keys into compressed indices once
and performs O(1) array gathers per hop. At 4,096 keys, 4,096 hops, the
mean paired query-only speedup is 85.20x, but 3.15x including construction.
At 65,536 keys it is 37.68x query-only, and 0.84x including construction:
jump index loses for this single workload. Its additional storage also
exceeds the direct compact table. Short chains and frequently changing
graphs do not justify jump construction. No default promotion or learned
capacity improvement. Reproduce stronger control with
`PYTHONPATH=src:. python -m experiments.scaling_memory.strong_reference`.

The adversarial absent-ID check and unit tests reject missing keys,
differentiate terminal endpoints from missing intermediate observations,
verify latest-write overwrite and preserve old snapshots. This is exact
identity, so aliases or semantically equivalent renamed keys remain
unrecognized rather than hallucinated.
