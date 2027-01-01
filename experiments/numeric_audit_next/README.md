# Binary-carry coordinate discovery (conditional arithmetic)

Source is `src/agi_ai/doubling_discovery.py`; standalone opt-in entry point
`discover_by_doubling` has the same signature and result type as
`discover_mapping`. Run with `PYTHONPATH=src python experiments/numeric_audit_next/run.py`;
tests: `pytest tests/test_numeric_audit_next.py`.

For radix n, let each digit's unknown numeric coordinate be x in [0,n).
The supplied addition/carry oracle yields D(x)=2x mod n and c(x)=floor(2x/n).
Iterating gives 2^k x = n B_k + D^k(x), where B_k is the integer represented
by the k observed carries in chronological order. Thus B_k=floor(2^k x/n).
For k=ceil(log2 n), adjacent x values differ by at least 1 in their scaled
coordinates and the inverse is x=ceil(n B_k/2^k). All n answers to
digit-plus-itself suffice to compute the coordinates, without repeated
generator searches, exhaustive permutations, or externally supplied zero/unit
symbols. The proposed mapping must be bijective and satisfy all observed
doubling constraints; the successor verification adds n-1 novel queries.
This is exactly 2n-1 unique checks on successful runs (O(n log n) graph
traversal, excluding the implementation's existing linear-index Mapping cost).
With exact observation error probability <=u<1/2, independent conditional on
query history, fixed odd repetitions R >= log(2n/alpha)/(2(.5-u)^2) bound
probability of any incorrect accepted majority by alpha, conditional on valid
calibration. Uncalibrated and insufficient budgets abstain. No learned neural
parameters; this is a mathematical deduction under specified prior knowledge.

## Paired experiments

Five seeds; randomized independent coordinate permutations and deterministic
matched per-query noise streams between methods. 200 actual CPU runs: five
radices, two noise rates (0,.1), two budgets (4096,250000) and two methods.
Noise corrupts either result digit or carry. Supplied upper bound .2 for
noisy trials is not autonomously calibrated. No wrong returned mapping in
these in-family trials. Mean calls with 250000 budget (all 5/5 recovered):

| radix | cycle, exact | doubling, exact | cycle, noise .1 | doubling, noise .1 |
|---|---:|---:|---:|---:|
| 10 | 24.6 | 19 | 1303.8 | 855 |
| 32 | 92.2 | 63 | 6177.4 | 3213 |
| 64 | 164.2 | 127 | 12315 | 6985 |
| 128 | 321.4 | 255 | 26033.4 | 15045 |
| 256 | 718.4 | 511 | 63937.6 | 32193 |

At radix32 with noise .1 and budget4096, cycle recovers 0/5, doubling 5/5.
At radix64 and above both methods abstain on every noisy low-budget trial.
No proof of superiority over optimal active query selection; R deliberately
uses conservative concentration bounds, not exact binomial or sequential
stopping. Different query order and confidence allocation are both involved
in the observed call reduction, not an isolated timing comparison.

## Falsification

25 additional adversarial oracles differ at exactly one randomly selected
unprobed, nondiagonal addition cell with nonunit right operand. Every one
passes the doubling+successor tests but gives a wrong conditional model
prediction at its corrupted cell. This counterexample does not violate the
in-family identification proof; it violates its supplied arithmetic-family
assumption. General arbitrary operation-table identification cannot be
guaranteed without querying every possible cell or adding structural
assumptions. If a single cell is wrong among N unprobed cells, m uniform
distinct held-out queries detect it with probability m/N. Even noiseless
certification cannot prove unknown operation discovery, nor infer subtraction
or incoming-carry behavior from these addition-only checks. Do not promote
this experiment as autonomous cognition or unconditional arithmetic
certification. Existing core defaults unchanged.
