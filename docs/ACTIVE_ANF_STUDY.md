# Structured and adaptive observations for low-degree Boolean ANF

## Target family

The target is an algebraic normal form over eight Boolean variables with
maximum monomial degree three. Its coefficient space contains 93 Boolean
coefficients: 1 + C(8,1) + C(8,2) + C(8,3) = 93. Every input assignment gives
one linear equation over GF(2).

## Noise-free structured design

The fixed design queries all inputs whose Hamming weight is at most three.
There are 93 such inputs. Ordered by subset size, its evaluation matrix is
triangular with unit diagonal and rank 93.

| Random queries | Full-rank samples | Mean rank |
|---:|---:|---:|
| 93 | 23/100 | 91.98 |
| 96 | 76/100 | 92.75 |
| 100 | 93/100 | 92.92 |
| 112 | 99/100 | 92.99 |
| 128 | 100/100 | 93.00 |

The structured design guarantees full rank with 93 queries for this finite
function class. It is a fixed algebraic design, not an adaptive policy.

## Fixed repetition under label noise

With independent label flip probability p and odd repetition count r, the
majority-vote error probability for one query is the upper binomial tail:
q(p,r) = sum C(r,j) p^j (1-p)^(r-j), for j > r/2.

Exact recovery of the 93 coefficients by independent majority decoding
requires all 93 answers to be correct, so its probability is (1-q)^93.

| Per-label noise | Repeats | Majority error/query | Exact all-93 recovery |
|---:|---:|---:|---:|
| 5% | 1 | 5.0000% | 0.848% |
| 5% | 3 | 0.7250% | 50.829% |
| 5% | 5 | 0.1158% | 89.784% |
| 5% | 9 | 0.0033% | 99.692% |
| 5% | 15 | 0.000018% | 99.998% |
| 10% | 1 | 10.0000% | 0.0056% |
| 10% | 3 | 2.8000% | 7.128% |
| 10% | 5 | 0.8560% | 44.955% |
| 10% | 9 | 0.0891% | 92.045% |
| 10% | 15 | 0.00336% | 99.688% |
| 20% | 1 | 20.0000% | effectively 0 |
| 20% | 3 | 10.4000% | 0.0037% |
| 20% | 5 | 5.7920% | 0.389% |
| 20% | 9 | 1.9581% | 15.895% |
| 20% | 15 | 0.4240% | 67.359% |

## Sequential confidence-based stopping

The adaptive control treats each query as a two-hypothesis sequential test.
Each observed label increments a score by +1 when it agrees with the current
candidate and -1 when it disagrees. It stops when the absolute score reaches h,
where h = ceil(log(n/alpha) / log((1-p)/p)). For n=93 and a familywise error
budget alpha=1%, this makes the per-query error bound at most alpha/n; a union
bound then gives at least 99% probability that all 93 labels are correct.

| Label noise | Boundary h | Exact recoveries / 2,000 | Mean total observations / 93 queries |
|---:|---:|---:|---:|
| 5% | 4 | 1,998 | 413.230 |
| 10% | 5 | 1,998 | 580.879 |
| 20% | 7 | 1,991 | 1,085.425 |

The simulation assumes the noise rate is known and flips are independent,
symmetric, and stationary. These are oracle-noise controls; they do not yet
estimate an unknown noise rate, detect adversarial or drifting noise, or use
redundant equations for joint error correction. The mean observation cost is
simulation-specific; the familywise guarantee comes from the likelihood-ratio
boundary and union bound, not from the Monte Carlo frequency.

## Reproduction

Run from the repository root:

    python -m experiments.active_anf_rank
    python -m experiments.noisy_active_anf
    python -m experiments.adaptive_noisy_anf
    python -m pytest tests/test_active_anf.py
