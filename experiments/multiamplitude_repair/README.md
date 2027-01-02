# Independent multi-amplitude residual and exploration audit

The concurrent main branch study `binding_execution/local_state.py` treats
every changed location as having one current amplitude. This assumption is
explicit in its docstring, but its single amplitude is overwritten by each
nonzero observation. With two disjoint/oppositely signed regions, a previously
unobserved point can therefore receive the amplitude of the wrong region.
We preserve measured values and distinguish proposals from observations
(`src/agi_ai/residual_evidence.py`); a proposal is never a certificate.

## Matched readout experiment

Five fresh data seeds, 64 worlds per seed per condition, five families:
rectangles, intersecting/disconnected dual changes with independently drawn
opposite amplitudes, rings, tiny regions and clean. The original fitted
ternary neighborhood probability table and query policy is reused, and every
readout uses **the same 72 observations**. 1,600 independent condition-worlds,
115,200 actual oracle observations, 8,000 readout-world evaluations.
No optimizer updates (the probability counts and order are fitted on 4,096
training masks per seed, not gradient-trained).
The source baseline is known correct and change remains stationary and
noise-free. The cache treats unobserved cells as zero for scoring, not as
certified zero. The local hypothesis requires two agreeing measured nonzero
neighbors and no conflict; it never expands from guesses. Thresholds .5 and
.98 inherited/chosen for sensitivity comparison, not tuned on held cases.

| dual changes, 320 worlds | exact maps | cell errors | false nonzero | wrong nonzero amplitude |
|---|---:|---:|---:|---:|
| observed cache |130|2634|0|0|
| global .5 |103|2638|851|21|
| local .5 |104|2461|499|4|
| global .98 |131|2550|0|0|
| local .98 |131|2550|0|0|

Local .5 reduces wrong nonzero amplitudes 21→4, but loses exact maps relative
to the plain cache. At .98 local and global are identical in these worlds;
84 correct unobserved guesses, zero wrong. This is not a calibrated guarantee.
Ring .5 errors global347→local346 versus cache330. Rectangles and clean
were already 100% exact. Tiny worlds remain mostly unresolved. No promotion.

## Exploration allocation (fresh independent worlds)

Same five seeds at separate RNG offset, 1,600 more condition-worlds, three
independent policies and 345,600 actual queries. Test whether every 4th/8th
post-detection query reserved for farthest unvisited point beats the original
local probability policy. Cache-only readout, known observed values, exactly
72 unique queries per world. Dual cases fully exact original133/320,
explore4=63/320, explore8=94/320; all amplitudes detected269/262/257.
Ring exact288/201/261. Naive diversity wastes local boundary queries; reject.

## Verification

```sh
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.multiamplitude_repair.run
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.multiamplitude_repair.explore
PYTHONPATH=src python -m pytest tests/test_residual_evidence.py
```

Separate measured and inferred residuals even when a local inductive bias
improves pointwise errors. This is restricted adaptive repair of a known
spatial state, not general semantic knowledge. Unknown topology, noise,
unseen outlying changes and post-window drift remain unresolved.
