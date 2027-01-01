# Continual learning on CPython modules

Run `PYTHONPATH=src:. python -m experiments.continual_stdlib.run` with CPU PyTorch and CPython 3.12.16. Start from the joint AutoWriter seed-101 checkpoint in stdlib_joint. Adapt on csv and ipaddress. Evaluate on pprint and fixed old training windows, plus synthetic graph and rule tasks. The old held-module panel includes csv and ipaddress, which become adaptation data. Only pprint remains held out from both stages. Source hashes and curves are recorded in results.json.

Three adaptation seeds, 100 Adam steps, learning rate .003. Compare frozen, new-only, 25% old-code replay, and replay with graph and rule losses. Replay uses 48 new and 16 old examples per step, versus 64 new in new-only. Joint replay uses additional synthetic examples and compute. A single checkpoint initializes all arms.

| Mean | Frozen | New | Replay | Joint replay |
|---|---:|---:|---:|---:|
| Old training BPB | 3.2423 | 3.1928 | 3.1269 | 3.1353 |
| Held pprint BPB | 3.6671 | 3.5833 | 3.5319 | 3.5351 |
| Rule accuracy % | 100 | 84.73 | 91.73 | 100 |
| Graph 3 steps % | 76.95 | 78.39 | 78.26 | 79.62 |
| Graph 6 steps % | 38.87 | 41.86 | 40.62 | 41.15 |

The old training sample measures retention on seen data. The held module shares CPython provenance. The seed-201 joint replay checkpoint is saved and reloaded for evaluation.
