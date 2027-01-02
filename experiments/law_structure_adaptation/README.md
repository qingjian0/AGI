# Unknown affine change structure and evidence-conditioned auditing

Follows sparse-Walsh induction (robust refit erased real rare changes)
and local residual repair. Given a frozen old law, binary interventions
and a constant-amplitude residual on an unknown affine coset,
residual(x) = A [H(x xor a) = 0], H in GF(2)^(r × n).
Unknown rows of H can include any axes. No full candidate laws, correct
support or rank labels given; binary axes, known baseline, coset family
and rank cap are strong supplied priors.

## Quotient induction

Find positive anchor a with fresh evidence and measure A. For each coordinate
e_i, compare unknown syndrome H e_i with each existing representative u.
Probe a xor e_i xor u; positive iff H e_i = H u. If one matches, assign its
label. If none, extend the basis by e_i and double representatives.
XOR of coordinate labels yields every new syndrome. Exact clean coset
membership and adequate budget imply recovery in at most n*2^r membership
requests. Multiple matches contradict this family; the full variant abstains,
including on rank-cap overflow or budget exhaustion. The first-match variant
stops at the first positive: valid under the coset assumption only, and can
hide contradictory evidence outside it (explicit regression test). Neither
records guesses as observations. Actual test harness enumerates candidate
and held truth offline for exact scoring/stratification, so no asymptotic
timing or full-model speed claims.

## Matched noisy/stationary panel

5 seeds × 8 worlds × 2 dimensions (10,14) × 7 conditions × 4 arms:
560 condition-worlds, 2,240 arm-worlds. 860,160 raw discovery calls and
430,080 fresh audit calls. Each arm gets 384 raw calls, once per unique
point or three repeated votes. Active syndrome freezes proposal once built,
fills remaining budget with distinct random measurements. Strong full
Walsh OMP uses uniformly sampled points, same budget, term cap 8,
and thresholds fitted response at half largest measured residual
(binary constant-amplitude prior). Separately audit fixed candidates with
96 fresh raw calls per uniform or half predicted-positive stratified audit.
Strict zero mismatch gate; also report exploratory tolerant threshold.

| Condition, 80 worlds per arm | random OMP1 exact | random OMP3 exact | syndrome1 exact | syndrome3 exact |
|---|---:|---:|---:|---:|
| clean rank 2 |80|80|80|80|
| clean rank 3 |80|78|80|80|
| independent 10% bit flips |80|66|0|8|
| persistent 10% fixed input flips |79|16|0|0|
| union, single point, or late change |0|0|0|0|

Exact equality over all offline domain points with final truth. Under
independent noise OMP1 recovers all 80 but strict noisy audit accepts zero;
OMP3 accepts 27/80 uniform audits. The global-fit baseline is decisively
stronger than exact syndrome under noise. Persistent noise OMP1 recovers
79/80 but same corrupt source rejects all. Rare point changes evade both
audit designs; no detected anchor is merely unverified absence. Late
change: all 80/80 per arm recover and accept the old-current map, then
become wrong after the change. No future guarantee.

## Low-query discovery breakthrough and independent confirmation

Exploratory 270 condition-worlds, 540 OMP/full-syndrome arms plus 270
first-match arms on same worlds. 57,600 discovery and 77,760 audit calls.
Early stop added after observing full scan's budget failure, so those
same-world comparisons are exploratory.

| Clean rank 3, 30 worlds per arm | Full syndrome | strong OMP | first-match syndrome |
|---|---:|---:|---:|
| n=10, 48 raw queries |2/30|7/30|21/30|
| n=14, 80 raw queries |1/30|15/30|29/30|
| n=18, 128 raw queries |12/30|23/30|30/30|

Independent confirmation, settings fixed: 3 new seeds ×12 worlds per seed,
each dimension. 216 condition-worlds, 648 arm-worlds, 41,472 discovery and
62,208 audit calls. Clean rank-3: first-match 27/36 vs OMP10/36 at 10D;
33/36 vs OMP19/36 at 14D; full scan 0/36 and 4/36. Thus a genuine matched
query-budget benefit in the constrained family, without supplied supports.

Outside family remove a rank-6 subspace from the rank-3 coset (hole) or
add equally sized disjoint rank-6 coset (island). Each alters 1/64 global
domain. Confirm first-match incorrect accepted hole 7/72 uniform→0/72
stratified, but extra island 14/72→20/72. Full scan abstains for both.
The first-match gain trades away contradiction detection.

For fixed proposal and clean stationary truth, conditional error fractions
e+ and e- in remaining predicted-positive and negative populations, and
uniform fresh samples without replacement inside each stratum, no-error
probability at most (1-e+)^q+ * (1-e-)^q-. Uniform sampling uses global
population-weighted error. Stratification better detects holes concentrated
inside a small positive region but can miss outside islands. Neither
guarantees unseen or future data, or correlated/noisy source outputs.

## Adaptive fresh-source confirmation

Separate 80 antecedents learned on 192 clean queries each and frozen.
Development budget128 failed on one antecedent, so 192 chosen for
completed run, not a preregistered optimum. Reuse antecedents across nine
changed-world/source cases, 720 condition-worlds; five arms/3,600 arm-worlds.
15,360 learning observations +345,600 fresh audit calls. All policies get
96 calls. Uniform-tolerant accepts ≤12 single-source mismatches. Paired
uniform checks 48 points in both sources, rejects confirmed disagreements.
Adaptive checks fresh points, uses second measurement only on discrepancy,
then explores with remaining allowance; same-source repeat vs second
supplied source. Stratified variant interleaves predicted positive/negative.
Accept when no confirmed discrepancy/unresolved final mismatch.
Known source identities supplied; independence not inferred.

| 80 worlds per policy | Uniform tolerant accepts | Paired uniform accepts | Adaptive same source accepts | Adaptive second source accepts | Adaptive stratified accepts |
|---|---:|---:|---:|---:|---:|
| clean correct candidate |80|80|80|80|80|
| true hole (all accepts wrong) |80|43|22|22|0|
| true hole + independent noise (wrong) |53|30|10|13|0|
| true extra island (wrong) |80|34|16|16|30|
| independent 10% sensor noise, no true change |61|43|34|35|35|
| independent persistent masks, no true change |66|58|0|31|35|
| shared persistent masks, no true change |66|0|0|0|0|
| shared hole-shaped error, no true change |80|43|22|22|0|
| late structural change (all accepts wrong) |80|80|80|80|80|

Adaptive second-source confirmation recovers some correct acceptances
under independent persistent noise (0→31/80 compared to same-source repeat),
but fixed paired baseline has greater true acceptance. Stratification
detects holes with/without noise, worsens island wrong accepts (16→30).
No universal winner. **400 exact paired transcript hashes** (locations,
channels, measured values) and decisions are identical for real hole and
unchanged law with hole-shaped corruption shared by both sources, despite
opposite truth. Rejection proves inconsistency, not actual structural
drift. Correlated sensors and future changes cannot be cured by voting.

## Integration and reproducibility

Opt-in agi_ai.affine_patch immutable representation, rank/finite validation,
bounded quotient search (exact/first-match) and strict categorical majority.
No defaults changed. Four tests pass. Final controlled total **1,890,240
raw oracle calls** (paired strategies/audits not independent-world counts;
excludes development/debug runs). Raw per-world records with deterministic
generation seeds are compressed JSON. Timings measurement-specific, not
deterministic. No gradient updates or new weights, no cognition promotion.

Free CPU reproduction with PYTHONPATH=src:. OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1. Run modules experiments.law_structure_adaptation.run,
.low_budget, .early_exit, .confirm, .source_confirmation in that order;
then python -m pytest tests/test_affine_patch.py.
