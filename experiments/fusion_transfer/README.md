# 09: Three-source fusion under document shift

The prior routing run found that the unbounded learned three-source gate
could regress BPB on the historical evidence_calibration.py panel relative to
the uncalibrated 6:1:1 mixture. This experiment asks whether document-balanced
calibration and a fixed mixture floor make that failure less severe without
discarding the dynamic gains. It extends the existing `agi_ai.routing.Router`;
the default model is unchanged.

## Reproduction

From the repository root with the train extra installed:

    PYTHONPATH=src python experiments/fusion_transfer/run.py --seeds 10
    PYTHONPATH=src python -m pytest tests/test_fusion_transfer.py -q

Reference source commit: 9e62542acad41233694bab2e78849e8f4924d5f6.
Exact document hashes are in results.json. Each seed starts a fresh HybridModel,
160 joint Adam updates using the historical training source files. Three
experts (frozen suffix table, local copy, neural generation) then freeze.
All methods see the same distributions and labels on three calibration files,
weighted equally per document. No test labels enter the fit. Comparators:

* original: (.75, .125, .125)
* constant: convex maximum likelihood on the simplex, 100 EM iterations.
* dynamic: existing feature-conditioned linear gate, 100 Adam updates.
* anchored: same gater and schedule, with mixture weights
  w = .5 * original + .5 * softmax(gate(features)).

The latter's fixed positive floor is a deliberate robustness prior, **not**
a guarantee against regression. The anchor fraction was fixed to 0.5 before
running, not chosen from test scores. All three learned gate fits use identical
calibration observations; computation/parameter counts are not identical to
the no-fit original and EM baseline. Dynamic and anchored each have 39
parameters and identical optimization budgets. The model has 26,098 neural
parameters and the unchanged suffix table has 46,491 entries, 58,733
key/continuation count cells. The reported 621,122-byte payload estimate counts
key bytes, one key-length byte, one byte per continuation and four per count;
it omits framing and Python object overhead and is **not** observed RSS.
Seed-zero router weights are provided; retrain backbone and suffix store from
the recorded source files as in the reproduction command.

## Actual CPU result

Ten seeds, 1,600 fresh backbone optimizer updates and 2,000 router Adam
updates plus 1,000 EM iterations. Metrics below are macro averages of
per-document BPB (lower is better) and accuracy (%). The four held-out
files are new to this routing study; existing repository data may share
templates or boilerplate. They are not an external-language benchmark.

| Whole holdout document | original BPB | EM constant | dynamic | anchored | original acc. | anchored acc. |
|---|---:|---:|---:|---:|---:|---:|
| core.py | 3.65637 | 3.56405 | 3.51406 | 3.52360 | 41.613 | 46.056 |
| retention.py | 2.56455 | 2.59736 | 2.52428 | 2.52545 | 60.317 | 62.251 |
| state.py | 3.29267 | 3.23554 | 3.17166 | 3.18213 | 47.162 | 50.586 |
| test_core.py | 4.18016 | 4.10208 | 4.09129 | 4.08859 | 35.270 | 36.814 |
| Macro | 3.42344 | 3.37476 | 3.32532 | 3.32994 | 46.091 | 48.927 |
| Historical (evidence_calibration.py) | 2.26696 | 2.34886 | 2.26955 | 2.26739 | 62.288 | 63.790 |

The anchored gate improves fresh macro BPB over original on all ten seeds,
mean difference -0.09350, paired t interval [-0.09869,-0.08831].
Compared with EM constant -0.04482 [-0.04910,-0.04053], 10/10 improved.
Compared with unbounded dynamic +0.00462 [0.00311,0.00613], 1/10 improved.
On historical file the anchored gate reduces mean regression vs unbounded
dynamic by 0.00215 BPB, but still regresses vs original by +0.00043
[-0.00205,+0.00291]; only two of ten seeds improve. Interval describes
initialization variability, not document-population uncertainty.
The anchor therefore buys limited resilience at a small fresh BPB cost.
No default promotion: no evidence of dominating the unbounded gate on new
files and no robust historical improvement. Improving this gate further is
lower priority than learning the representations consumed by the experts.

The experiment evaluates byte prediction, not language understanding.
Files do not cross train/calibration/test splits but within-file windows
overlap and cross-file semantic contamination is not certified. All data
come from the same repository, and the historical panel was inspected before
this research. None of these results establishes general cognition.

After the state carry repair, the runner uses Git objects at the stated pinned
commit for all data files; shallow checkouts may need
`git fetch origin 9e62542acad41233694bab2e78849e8f4924d5f6`.
