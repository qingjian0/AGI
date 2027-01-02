# Reranking visible Python identifiers

Run from experiments/asc_core on CPython 3.12.16 with torch 2.16.0+cpu.

    python candidate_rank.py > refit.json
    python candidate_rank.py --replay

Frozen full-context hybrid-state.json (seed 0). Keep up to eight candidates
by copy logit. Teacher-force every candidate through the byte GRU from the
same context state. Score the name and EOS. Gold is used only for evaluation
and calibration, never as a candidate source. The original task selects
return-expression identifiers from functions with at least two known names.

Select on 394 TEST examples by exact matches then fewer changes, breaking
remaining ties by configuration order. The 15 configurations are copy alone,
total or mean log probability alone, and copy plus either statistic times
0.01, 0.03, 0.1, 0.3, 1 or 3. The winner adds 0.3 times mean log probability
to the copy logit (240 vs 224). Freeze this choice before interpreting
the 68 new modules. Exact context duplicates are removed against training,
calibration and all earlier evaluation splits.

| Group | N | Copy | Sum only | Mean only | Selected | Fixed | Broken | Gold in top 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GUI |1049|818|533|525|841|36|13|1037|
| Other |849|529|242|261|527|20|22|829|
| Combined |1898|1347|775|786|1368|56|35|1866|

Of 139 changes, 48 remained incorrect. GUI contributes the entire net gain
and offsets a small drop elsewhere. Repeated patterns within modules can
correlate errors. No default inference change. This cannot recover names
outside the shortlist. The study does not establish throughput gains,
cross-seed robustness or generalization beyond the standard library.
Next compare against copy at matched compute and report per-project changes
on external repositories, keeping the coefficient fixed.
