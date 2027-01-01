# Empirical per-capability trust-region continuation

One inherited 30,080-parameter CopySequence(31) checkpoint, no new model parameters or task IDs. Two paired data seeds; 45 optimizer calls per arm. Three arms share the exact new and replay training batches and fixed anchor supervision: ordinary joint AdamW (0.001), low-LR joint (0.00025), and empirical trust-region filtering of the ordinary proposal. Each trust iteration computes the same gradients and AdamW proposal, then tests weight interpolation fractions 1, 1/2, 1/4, 1/8. Accept the first whose empirical cross-entropy on each of five old anchor tasks is no more than its initial loss + 0.06 nats per byte. If all fail, restore the previous weights. Adam optimizer moments and step counter are not rolled back, so this is NOT a conventional constrained optimizer. Full rollback calls are separately identifiable via zero fractions; `updates` counts optimizer calls, not necessarily changes to parameters.

Anchor supervision is explicitly included in the ordinary and low-LR losses too (same access and training exposure). Trust filtering consumes additional no-gradient forwards and two parameter copies; 30,080 float32 parameters imply 240,640 bytes of proposal snapshots, excluding temporary interpolation allocations and original optimizer state. This is an empirical finite guard, not a bound on population forgetting. It differs from a KL penalty or learning-rate sweep by checking the actual proposed weight update against each anchor capability.

New outcomes are actual CPython string methods upper/lower/swapcase; held method families capitalize/casefold, all built-in string methods with generated calls and fixed visible support examples. Every pair reverses a random input, matches the full prompt's byte multiset, and differs in actual answer. Held length 5–7 vs 3–4 for training, with seen-family longer panel as length-shift control. No runtime function calls by the neural model, no target length supplied, 24-byte greedy output limit and newline termination. This is restricted API behavior, not general semantics. The old independent code panel comes from 3 separately held CPython modules (32-byte overlap screen); Boolean, associative memory and correction metrics retain the earlier fixed answer-span protocol and are not counted as unconstrained free generation. Old copy panel uses fresh longer inputs to previously trained APIs. New method families are distinct in this experiment, not a claim that the entire historical model never observed similar behavior. The secondary independent-source probe uses new actual calendar/string/textwrap calls and a fixed free generation limit; predecessor has already been tested on these families. All test outcomes are evaluation only.

Reproduce:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.continual_free_generation.run --steps 45
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.continual_free_generation.independent
PYTHONPATH=src:. python -m pytest tests/test_continual_free_generation.py
```

`results.json` stores exact outputs in hex, matched target byte counts, anchor losses and fractions, manifests, hashes, and verified reload metrics. `train_seconds` in the raw result includes final evaluation time due to timestamp placement after the final score call; do not treat as pure training throughput. `checks` counts guard trials (five tasks per trial), not total model calls. The same fixed held panels are reused across seed arms; two data seeds are NOT independent model initializations or independent held sources.

## Actual result (45 steps × 3 arms × 2 paired seeds, CPU)

270 AdamW optimizer calls; only 9/90 trust-arm calls accepted a parameter change, 81 restored. All 6 resulting weights reloaded and independently matched their old-task evaluation. 345 guard trials × 5 tasks = 1,725 additional guard task forward calls. The other arms both completed 90 ordinary updates.

| Metric | Warm | Joint | Low LR | Trust |
|---|---:|---:|---:|---:|
| Held casing free exact (two seed runs, same 48 prompts) | 0/96 | 0/96 | 0/96 | 0/96 |
| Held casing paired answer rank (two seeds) | 22/48 | 38/48 | 34/48 | 27/48 |
| Held casing BPB (pooled answer-byte weight within seed, mean seeds) | 4.7883 | 3.6550 | 3.7900 | 4.0352 |
| Seen-family longer-input BPB | 6.3880 | 4.4173 | 5.0777 | 5.6799 |
| Old copy panel macro BPB | 2.5693 | 2.8121 | 2.7035 | 2.6606 |
| Old independent code BPB mean seed | 3.8708 | 3.8733 | 3.8426 | 3.8509 |
| Maximum anchor drift seed 307 (nats) | 0 | .16878 | .14128 | .05934 |
| Maximum anchor drift seed 317 (nats) | 0 | .18189 | .10684 | .05946 |

Held panel contains 20/48 answers with at least one byte absent from the raw prompt, and seen longer input panel 32/48. No complete free generation even for copyable cases; teacher-forced improvements are not sufficient. The separate independent-source evaluation has 18 actual held calls (9 pairs) from calendar.weekday/string.capwords/textwrap.shorten for each checkpoint, all free generation 0/18. It does not establish source transfer.

The strict empirical trust filter restricts anchor drift, but the old copy held score still degrades and the model almost stops learning (4 and 5 accepted proposals per seed, mostly reduced fractions). Joint learns new teacher-forced answers better, and low LR keeps old code better than trust. Trust had 1.43–1.45× observed elapsed time vs joint including final eval, not a standalone training-throughput measure. No evidence to promote this optimizer; a future method should estimate mutually compatible update directions rather than reject nearly every update. These are local models on synthetic API invocation distributions, not evidence of broad cognitive ability.
