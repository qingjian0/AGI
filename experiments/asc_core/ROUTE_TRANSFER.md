# ASC-Core source ranking and paired repair

Run from experiments/asc_core on Linux with CPython 3.12.16 and torch 2.16.0+cpu.
Use a scratch copy to avoid overwriting the reference data.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python route_transfer.py > route-transfer.json
    OMP_NUM_THREADS=1 python paired_repair.py > paired-repair.json

Training uses source_transfer.py, AST-supplied local candidates and masked
return loads. Each of 16 seeds fits six listwise rankers from scratch on
the same 400 minibatches of 64 examples. The 2147 training masks, 394 prior
test masks and 775 additional masks from FRESH are deduplicated in that
order. Each result pair gives top-1 counts on prior and additional masks.
Mean averages three shared-scorer outputs. Gate learns per-candidate weights.
Simple mean leads both splits (78.68%, 70.61%); gate (78.44%, 70.21%) has
no demonstrated benefit. These are context features, not decoding speeds.

Replay checks both scores from seed 0 gate weights. For 25 paired holes in
five trusted colorsys functions it compiles 1032 local-name edits. Both
holes are hidden during scoring. The original function supplies labels.
Adaptive chooses from five triples by minimizing candidate-output collisions.
A second label is requested only if survivors split on another triple.
Candidate outputs are precomputed (5160 calls); the 31 selected labels
count logical oracle queries for this policy, not total runtime calls.
All policies share 256 random test triples. Rows give held-out success,
exact name recovery and survivor count. First choice passed 6/25, fixed
one probe 23/25, adaptive one 24/25, fixed two 24/25, adaptive up to two
25/25. Second probe policy was added after seeing the first failure.
This diagnostic reuses functions and masks and needs new replication.
No open-ended synthesis, full-project execution or full CI was tested.
