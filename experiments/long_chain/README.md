# Long-chain reasoning and memory

All experiments use the existing auto-writer seed-20 checkpoint. Adaptation
seeds vary the data and optimizer trajectory, not the initial pretraining.
No paid compute or external pretrained model is used.

## Reproduce

From the repository root with CPU PyTorch installed

```bash
PYTHONPATH=src:. python experiments/long_chain/run.py --seed-start 0 --seeds 3 --steps 90 --batch 16 --eval-n 256 --weights-dir experiments/long_chain/weights
PYTHONPATH=src:. python experiments/long_chain/run.py --seed-start 3 --seeds 3 --steps 90 --batch 16 --eval-n 256 --output experiments/long_chain/confirmation.json
PYTHONPATH=src:. python experiments/long_chain/pointer.py
PYTHONPATH=src:. python experiments/long_chain/overwrite.py
```

The frozen model is compared with short teacher forcing, mixed-depth
teacher forcing, differentiable soft rollout, and rollout plus byte/rule
replay. Mixed depths are 3, 6 and 12. Equal update counts do not imply
equal compute or supervised hops. Evaluation reports teacher-forced
accuracy, exact path, known-depth endpoint, soft endpoint and learned
stop-aware success separately. The exact graph reference checks the
observed typed edges. The replay checkpoint is seed zero.

## Findings

On confirmation seeds 3–5, 12-step endpoint accuracy was 36.72% frozen,
36.98% mixed teacher, 35.16% rollout and 34.24% replay. Exact paths
remained below 2%, and stop-aware success was zero for these arms.
Replay improved held-out byte BPB to 3.2051 versus 3.3917 frozen.
No fine-tuning variant is promoted as a long-chain solution.

The pointer study retains the observed pairs instead of compressing them
into a fixed matrix. On 640 synthetic graphs per length, direct attention
at temperature 12, 24 or 48 achieved 100% hard and soft endpoint accuracy
through length 96. The matrix reached 36.41% hard endpoint at length 12
and 2.50% at length 96. Graphs have unique typed keys and are supplied in
full. Known query depth is used. This is a structural retrieval advantage,
not evidence of learned general reasoning.

The overwrite study uses 12 keys with repeated conflicting writes. At
384 writes and 32 hops, the frozen matrix scored 34.22%, ordinary pair
attention 11.72%, and latest-write masking 100%. The mask uses exact
symbol identity and write order. Its storage and computation differ from
the matrix. The exact latest-key lookup also scored 100%. Soft reads
without a found-key check can return an arbitrary answer for absent keys;
`lookup_latest` returns an explicit found mask.

The optional primitives live in `agi_ai.pair_memory`. They are not enabled
in the default Core. Retained pairs require storage growing with the
number of observations, and attention reads scan the pairs. The latest
mask additionally allocates a key-indexed buffer. Evaluate capacity,
latency, missing keys, noisy observations and independent tasks before
selecting a general memory policy.
