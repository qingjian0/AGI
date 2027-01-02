# Semantic retention during active-query training

This experiment compares ordinary old-task replay, fourfold semantic
replay weight, and a one-sided global gradient projection. All arms use
the same inherited sequence checkpoint, training streams, query budget
and 240 updates per data seed. The tied query policy is the explicit
byte-matching representation from the relational-query experiment.

For projection, let g be the semantic gradient and h the combined
gradient of all other losses. If their dot product is negative, replace
h with h - (h·g)/(g·g) g. The update uses h + 0.35g after projection.
The weighted arm instead uses h + 1.4g without projection. Global clipping
and AdamW follow this operation, so the projection does not guarantee a
nonconflicting parameter update after optimizer preconditioning.

## Results

Held semantic BPB, lower is better:

| Seed | Before | Replay | Weighted | Projected |
| --- | ---: | ---: | ---: | ---: |
| 461 | 1.422 | 2.952 | 4.077 | 3.003 |
| 467 | 1.444 | 3.356 | 3.659 | 3.475 |

Neither intervention improves held semantic BPB over ordinary replay in
these two seeds. The tied query policy remains 384/384 informative on
each held and novel panel in every arm. This policy has an explicit
matching prior and is already effective before training.

The semantic panel uses 32 held examples per seed, drawn from different
function families than training. This small panel does not distinguish
all causes of degradation, including transfer and calibration. Data seeds
share one model initialization. See results.json for all task metrics,
conflict counts and exact-match scores. No method is promoted on this evidence.

## Reproduce

From the repository root with CPU PyTorch and NumPy installed, run

```bash
PYTHONPATH=src:. python -m experiments.semantic_retention.run
PYTHONPATH=src:. python -m pytest tests/test_semantic_retention.py
```
