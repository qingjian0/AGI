# ASC-18 — Skill preconditions from obstacle interventions

Run `PYTHONPATH=src:. python experiments/asc_effects/run.py` on Python 3.12. Requires the ASC-17 skills.json archive.

Probe each of 16 skills and four primitives in an empty arena and with each reachable offset blocked individually. A collision aborts execution. Required free offsets and displacement are translation invariant under deterministic cardinal moves. Single-block tests cannot identify general interactions or stochastic failure.

Seeds 896–1151 provide 256 fully visible static grids. Backward search subtracts a displacement then checks required offsets. Primitive uses single actions only. Delta-only ignores intermediate walls and aborts on collision without replanning. Contracts minimizes calls. Shortest minimizes primitive steps first, then calls. Heap ordering breaks equal-cost ties by coordinate. Planned counts include invalid plans. Calls are segments in the output plan, not searches or runtime. Composed means at least two multi-action segments.

All 4096 sampled contract predictions matched execution including 3320 blocked cases. Shortest routes are checked against independent BFS. This experiment assumes known position and map and does not consume ASC-16 beliefs.
