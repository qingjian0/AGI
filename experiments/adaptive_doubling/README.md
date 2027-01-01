# Anytime categorical oracle decoding for doubling discovery

This optional method changes repeat counts, not the arithmetic discovery
family. It assumes a deterministic modular-addition oracle with carry, a
supplied byte alphabet, and a valid bound u < 1/2 on the conditional
probability of an incorrect exact response at each call. No neural training,
operator discovery, or autonomous arithmetic understanding is claimed.

## Confidence argument

Let the true response count after t calls be N_t, and X_t = 2*N_t-t.
Conditional on the query and previous observations, its increment is +1
with probability at least 1-u, otherwise -1. For u>0 set
lambda = log((1-u)/u). Then exp(-lambda*X_t) is a nonnegative
supermartingale starting at one: the conditional expected multiplicative
factor is bounded by (1-u)*exp(-lambda)+u*exp(lambda)=1.

Accept any response only when its count exceeds *all other counts
combined* by integer h. Every false acceptance requires the true response
walk X_t <= -h; Ville's inequality bounds the probability of ever doing
this by exp(-lambda*h), regardless of the number or distribution of wrong
categories and independently of the stopping time. Set
h = ceil(log((2*n-1)/alpha)/lambda). The deterministic doubling decoder
makes at most 2*n-1 distinct adaptive queries; apply the conditional bound
to each, then a union bound. The first wrong accepted response therefore
has probability at most alpha, conditional on the supplied noise bound
and arithmetic-family assumptions. No independence between queries is
needed beyond the conditional bound; correlated systematic errors can
violate that bound. The u=0 case needs one response per query.

The implementation wraps the existing deterministic decoder with this
anytime oracle, preserving the query graph and accounting for every
response. Total budget exhaustion or malformed responses abstain. The
returned boundary and observed maximum repetitions are exposed, rather
than claiming a fixed repeat count.

## Matched CPU comparison

Five fixed random alphabets per radix n=10,32,128,256; paired per-query
noise tapes and equal total budgets 4096/250000 per trial. True fresh error
rates versus supplied bound: .05/.2, .2/.2, .35/.35 (valid) and .49/.2
(deliberately invalid). Both random carry errors and incorrect symbols
occur. Compare the existing Hoeffding-fixed implementation and a
stronger fixed-repeat majority decoder using the smallest odd binomial
tail-valid repeat count, allocated alpha/(2*n-1), with anytime decoding.
The binomial tail is valid under the same per-call conditional bound by
stochastic domination. All arms query the same deterministic decoder.
Include all abstentions and wrong returns; five seeds do not empirically
certify a small tail probability. Thirty additional trials use a
consistent *wrong* oracle, plus one unqueried subtraction counterexample.
Raw results include wall-clock times, but times are not isolated from
parallel CPU jobs, so the meaningful resource comparison is response
count, not speed on real hardware.

Reproduce: PYTHONPATH=src python experiments/adaptive_doubling/run.py ;
PYTHONPATH=src pytest tests/test_adaptive_doubling.py

## Results

Across 120 valid conditions per method, correct mapping return counts are
85 / 85 / 100 (Hoeffding fixed / exact-binomial fixed / anytime).
No wrong mapping was returned under the tested valid conditions.
At 128 symbols and .2 actual/bound noise, budget 4096: 0/5 versus
0/5 versus 5/5 success. At 256 symbols and budget 250000, all valid
regimes recover all 5 maps per method:

| True noise / bound | Hoeffding calls | Exact fixed calls | Anytime calls | Ratio to Hoeffding | Ratio to exact fixed |
|---|---:|---:|---:|---:|---:|
| .05 / .2 | 32193 | 19929 | 4567.2 | 7.05x | 4.36x |
| .2 / .2 | 32193 | 19929 | 6795.6 | 4.74x | 2.93x |
| .35 / .35 | 126217 | 94535 | 30830.4 | 4.09x | 3.07x |

At 256 symbols the 4096 cap remains too small for all tested nonzero
valid-noise settings: no 100x claim. The anytime arm spends more on
hard cases and may use the full cap whereas fixed arms abstain early.
Under .49 actual errors with .2 supplied bound, the anytime arm
returned the correct mapping in 21/40 conditions, versus 0/40 for
both fixed methods, but the advertised confidence does not apply.
All 30 systematic wrong-oracle trials returned their fake mapping;
neither confidence calibration nor consistency within queried cells
eliminates this identifiability problem. The unqueried subtraction
counterexample was also accepted. Keep this optional; it reduces
conditional query cost, not general cognitive errors.
