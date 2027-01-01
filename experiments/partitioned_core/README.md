# Task-routed subspace memory on Core

Compare the existing shared Core with an experimental task-conditioned
half-width memory. The route is supplied by the evaluator (byte, graph,
or rule); it is not learned. Each task uses its own state buffer.
Coordinate selections can overlap and all model parameters remain shared.
This is an exploratory candidate, not a replacement for Core.

## Reproduce

From the repository root, install the CPU training dependencies and run

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[train,dev]"
PYTHONPATH=src python experiments/partitioned_core/run.py --steps 100 --seeds 3 --weights-dir experiments/partitioned_core/weights
python -m pytest tests/test_partitioned_core.py
```

The checked-in JSON weights are seed 0 joint models. Load with
`RoutedCore(24, partitioned=...)` and
`model.load_state_dict({k: torch.tensor(v) for k,v in json.load(f).items()})`.
The results record source byte hashes and runtime. Seeds 0–2 each run
three single-task arms and one joint arm per architecture, 100 Adam
updates per arm, batch 32. Joint and single arms have equal per-task
exposure, not equal total compute or equal FLOPs. The joint loss is a sum
of three task losses. The same generated examples are used across arms.

## Results

Mean over three seeds. Graph depth 3 uses 512 episodes per seed,
rule uses 1,024. Byte BPB is lower-is-better.

| Model | Byte-only BPB | Joint BPB | Graph-only d3 | Joint d3 | Joint rule |
|---|---:|---:|---:|---:|---:|
| Shared | 3.3853 | 3.7986 | 39.00% | 37.70% | 99.97% |
| Routed | 3.3899 | 3.7498 | 23.11% | 19.53% | 98.47% |

Routed joint improves byte BPB slightly but loses graph and rule accuracy.
The active routed state has 144 scalars versus 576 for shared. Four routed
buffers would total 576 scalars, excluding overhead, but this experiment
allocates only the active buffer. It therefore does not isolate routing
from reduced active dimension. Parameters are identical at 28,970.

Training bytes come from state.py and evaluation bytes from capacity.py;
repository boilerplate can overlap. Graphs and rules are synthetic.
Results do not establish independent-domain transfer or general intelligence.
The routed candidate is not promoted. A next comparison should control
active dimension and state capacity separately and use independent sources.
