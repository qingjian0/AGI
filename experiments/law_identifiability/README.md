# Sparse high-order law discovery with fresh validation

The prior finite-law bank cannot express unknown operators, and an observed
trajectory certifies only that path. Here the unknown real-valued response
function accepts n independently intervenable binary variables. It may have
high-order interactions hidden from all marginal one-variable correlations.
The hypothesis is a sparse Walsh expansion

`f(x) = sum_k c_k (-1)^(<k,x>)`,

where the binary mask k can include any of the n variables, not just a
specified degree or pre-enumerated interaction set. Sparsity (four terms in
the fit), binary variables and random-access interventions remain strong
supplied assumptions. The basis and sparse-transform ideas are established
mathematics, not an original general learning theorem.

## Mechanism and proof boundary

For an n-by-b full rank binary matrix A and shift d, query
`x = Az xor d` for all b-bit z. The normalized Walsh transform of this
small panel yields bucket u:

`H_d(u) = sum_{k:A^T k=u} c_k (-1)^(<k,d>)`.

If a bucket contains exactly one nonzero interaction, comparing the anchor
panel with its n coordinate shifts reveals every bit of k from the signs.
Its coefficient follows by undoing the anchor sign. Multiple interactions
sometimes impersonate a singleton, so equal magnitudes and bucket agreement
are not sufficient certification. The candidate mechanism repeats three
random subspace sketches, tentatively subtracts discovered coefficients
from *existing* panels and identifies newly isolated supports. Finally it
fits all proposed supports by orthogonal matching pursuit (OMP). The simpler
fitted-peel comparator subtracts least-squares coefficients instead; omitted
interaction bias compromises exact singleton detection. The strong random
OMP comparator evaluates all 2^n correlations via full Walsh transforms,
with the same query count and term cap. No full truth table is observed by
any arm. A separate coefficient-only least-trimmed-square refit is a robust
local heuristic, not a robust transform or guarantee of correct support.

Relevant primary work: [Scheibler et al., sparse fast Hadamard transform](https://arxiv.org/abs/1310.1803),
[Li et al., An Active Learning Framework using Sparse-Graph Codes](https://proceedings.neurips.cc/paper_files/paper/2015/file/84438b7aae55a0638073ef798e50b4ef-Paper.pdf)
and [SPRIGHT](https://arxiv.org/abs/1508.06336). The implementation here is
small independent research code targeting the model's finite intervention
interface, not a reproduction of those papers' asymptotic bounds.

A frozen candidate receives 48 uniform fresh held-domain queries; any
mismatch rejects it. Conditional on the discovery transcript, a fixed
proposal, a clean stationary environment and independent uniform sampling
without replacement, a candidate wrong on fraction e of the remaining
domain passes with probability at most (1-e)^48. With zero mismatches, the
one-sided 95% bound on remaining-domain error fraction is
1 - .05^(1/48) = 0.06050 approximately. It is *not* an exact global
certificate or valid under future shift. An explicit test constructs a
rival changing one unobserved input which yields an identical discovery
and audit transcript with different behavior. No deterministic global
identification guarantee is possible without extra assumptions if any
intervention remains unobserved. The tests freeze the law's immutable
terms and reject invalid configurations/evidence.

## Actual matched CPU experiment

5 independent seeds x 8 worlds each x 2 dimensions (12,16) x 2 discovery
budgets (one or three sketches of 8(n+1) distinct query allocation) x 5
conditions x 4 methods = **3,200 arm-world evaluations**. There were
768,000 distinct discovery calls within arm-world, 153,600 independent
audit calls, and 398,130 independently sampled point evaluations excluding
each arm's discovery observations. Repeated strategies reuse paired
worlds, not independent samples. The 3-sketch fitter has exactly the same
observations as the unpeeled and fitted-peel variants. Different OMP design
uses the same number of queries, not identical intervention points.
The methods are structured open-loop query designs; peeling uses existing
evidence and asks no additional queries. No learned neural weights.

The 5 conditions are clean sparse four-term laws, outside-cap 12-term
laws, discovery-only corruption on fixed 10% of domain (+4 measurement,
clean audit), a stationary rare single-point patch (+6), and a late
constant shift (+2 immediately after all audit queries). Exact global law
equality for ordinary sparse laws follows by comparing all coefficients of
the unique Walsh expansion. A one-point patch has dense spectrum, hence
cannot be exactly represented by four terms at these n. All known
information is used only for offline scoring, never for candidate fitting.

| Dimension / budget | direct hash exact | fitted peel exact | exact-coefficient peel exact | full OMP exact |
|---|---:|---:|---:|---:|
| 12 / 104 clean discovery queries |13/40|13/40|13/40|40/40|
| 12 / 312 clean discovery queries |34/40|34/40|40/40|40/40|
| 16 / 136 clean discovery queries |19/40|19/40|19/40|40/40|
| 16 / 408 clean discovery queries |35/40|35/40|39/40|40/40|

Clean accepted forecasts were exact for these sampled worlds; the
outside-cap panel rejected every candidate across all four arms. However,
direct and peeled hashes failed all 160 noisy discovery worlds; full
least-squares OMP recovered just 1/160 exactly. In 16D three-sketch rare
patch, exact-peel accepted all 39 candidate proposals despite no exact
global recovery; OMP accepted 40. In 16D three-sketch late change,
exact-peel accepted 39/40 proposals and all 39 were wrong *after* the
shift, despite their clean pre-shift exactness. Audit cannot identify
rare/late changes merely by increasing confidence.

## Zero-extra-discovery robust refit

Replayed 480 already matched OMP arm-world settings (12/16 dimensions,
one/three sketches, clean/noisy/rare-patch modes, 40 worlds per setting).
On the same support and same discovery ledger, trim the worst 20% of
regression residuals and refit at most eight times. No new discovery
evidence for the refit; audits use identical random held samples.
Both proposals were auditable independently; actual replay 115,200
discovery calls and 46,080 audit calls. Counts below are paired, not added
to the number of independent worlds.

| Condition | baseline exact | refit exact | baseline audit accept | refit audit accept |
|---|---:|---:|---:|---:|
| clean |160/160|160/160|160/160|160/160|
| discovery noise |1/160|160/160|1/160|160/160|
| rare patch |0/160|0/160|149/160|160/160|

OMP recovered the correct underlying support in all noise-panel worlds:
the limiting factor was continuous coefficient bias, not interaction
selection. Refit repaired that bias in this particular independent
measurement corruption model. The rare-patch result exposes a cost:
robust refit erases real outlier structure as well as measurement noise.
Do not default to it or infer genuine novelty from residuals alone.

## Clean scaling beyond the initial grid

Separate 5 seeds x 2 new worlds x 20 and 22 variables x two arms =
40 additional evaluations (21,120 discovery queries; 1,920 audit).
Three sketches, 504/552 discovery queries respectively, 48 audit queries.
Both methods exact and accepted 10/10 at both sizes. Average proposed
candidate count four for exact-coefficient peel, while full OMP evaluates
1,048,576 or 4,194,304 supports. Measured elapsed discovery+fit median
seconds, with timing orders rotated across worlds on the free CPU:

| Dimension | exact-coefficient peel | full OMP | Scoped speed ratio |
|---|---:|---:|---:|
| 20 |0.015332|0.363540|23.71x|
| 22 |0.015370|2.108904|137.21x|

These are same-seed sufficient-query sparse clean instances, not a
comparison with the best published sparse transform, nor full model or
language speed. In the initial 12D/3-sketch panel exact-peel was slower
(0.00983 vs 0.00313 s); in 16D it was 0.01220 vs 0.01514 s. Timing includes
Python execution with other free CPU jobs running, is not deterministic,
and is stored separately. Strong full OMP baseline remains more accurate
at small query budgets and has a robust refit option. Higher density
or adversarial interactions, noisy audit, and unknown variable domains
are unresolved. No autonomous variable formation, learned new primitive,
or network capability promotion.

Integration: opt-in `agi_ai.sparse_walsh` helper (no defaults changed).
Reproduce with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:. python -m experiments.law_identifiability.run`,
then `... python -m experiments.law_identifiability.robust` and
`... python -m experiments.law_identifiability.scale`. Tests:
`PYTHONPATH=src:. python -m pytest tests/test_sparse_walsh.py`.
Six tests pass, Ruff clean. Actual results and timing JSON retained.
