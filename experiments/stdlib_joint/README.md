# Joint Core training on CPython sources

Run PYTHONPATH=src:. python -m experiments.stdlib_joint.run from the repository root on CPython 3.12.16 with CPU PyTorch 2.16.0. The training and evaluation module hashes are in results.json. Paths assume the CPython 3.12 standard library layout. The eight source modules yield 450087 contiguous training windows. Training samples with replacement. Three other modules are evaluated after excluding windows whose ten-byte context occurs in training. Overlapping windows remain within each split. This tests code prediction within one project.

Seeds 101–103, width 24, 200 Adam steps at 0.01, 64 examples per task per step. Each arm starts from scratch. The code-only controls share byte exposure with joint training. Joint adds synthetic typed graph and rule losses. Heads are externally selected. Compute and parameter counts differ. Curves sample training batch BPB every 20 steps. JSON state dictionaries for both joint seed-101 runs were reloaded and rescored exactly. Graph counts require both correct endpoint and first halt time out of 512. Rule counts are out of 1024.

| Model | Code-only macro BPB | Joint macro BPB | Joint graph 3 / 6 / 12 (%) |
|---|---:|---:|---|
| Core | 3.8548 | 4.1011 | 66.41 / 34.44 / 1.63 |
| AutoWriter | 3.8531 | 3.8916 | 75.98 / 39.58 / 0.91 |

Routing reduces byte interference but leaves a gap and lower depth-12 accuracy. No default change.
