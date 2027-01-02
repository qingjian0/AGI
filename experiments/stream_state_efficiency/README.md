# Exact compact learned frame state: reverse survival readout

Opt-in research implementation `agi_ai.compact_frame_route.CompactFrameRouter`
of the existing nine-coefficient experimental FrameRouter, retaining the
same supplied event grammar, declarations, synchronized stack lifecycle,
age/density/prior features, initialization and score state dict. No
default model or prior experiment changed.

For a frame f and queried variable v, the weight of a written literal i
at a read R is its write gate w_i,f times the read gate r_R,f times
the product of (1-w_j,f) over intervening writes j to the same variable,
and the product of frame survival masks over intervening POPs. Sum over f.
This follows directly by expanding the dense memory update
M <- M*(1-w)+w*one_hot(i). Later writes to different variables have no
effect. POP annihilates the discarded frame; subsequent PUSH does not
resurrect its old memory. Computing the coefficient by scanning **backwards
from the actual read** multiplies survival and accumulates the write
contributions, with no division and no future input. Future literal slots
are padded with structural zeros, as in the dense baseline.

With B batch rows, F frames, N distinct names, L literal writes and R reads,
the literal state storage changes from B*F*N*L to a history of O(B*F*L)
gates, B*F*N declaration state, and O(B*L) output per read. Compute trades
dense write propagation for reverse reads O(R*L*B*F) and matching masks.
Autograd saves gates/survival factors; logical saved bytes scale with
history and reads. Long many-read workloads can lose the benefit; this
is not a universal asymptotic memory/throughput claim. Exact hard stack
indexing is a stronger low-cost baseline for fixed symbolic semantics,
but not a differentiable equivalent of the soft nine-parameter router.
Here exactness means mathematical equivalence up to floating-point
roundoff; output is not claimed bitwise equal for soft probabilities.

## Actual paired CPU optimizer measurements

Inherited `scope_structural_generalization/1823_1.npz`, same fresh
batch of eight structured episodes each step, 8 AdamW steps per arm
and shape. Two arms × two shapes × 8 steps = **32 actual optimizer
updates, 256 episode exposures**. Both models trained all nine parameters.
Separate fresh worker processes, same seeds and labels, OMP one thread;
other agents active so speed is scoped/noisy. No GPU. Baseline is original
dense FrameRouter, not a weak handwritten approximation.

| Depth / variables | dense step s | compact s | speed ratio | dense logical saved bytes | compact | dense RSS KiB | compact |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 /16 | .047249 | .014154 | 3.34x | 2,454,229 | 84,349 | 322,364 | 319,148 |
| 16 /32 | .077674 | .027523 | 2.82x | 29,157,221 | 280,749 | 395,876 | 319,560 |

At depth16, logical saved tensor bytes fall 99.04%, measured peak process
RSS falls 19.28%. Logical saved bytes count forward autograd hook tensor
sizes (including aliases, not actual allocations); process peak RSS includes
runtime and transient allocations. Median wall-clock optimizer step,
not inference throughput. All training argmax exactly equal, worst loss
difference 5.96e-8, gradients 3.73e-8, final parameters 5.96e-8,
held probabilities 5.96e-8. Actual held probabilities and optimizer
evidence in compressed JSON; no additional trained checkpoint promoted.

## Frozen causal replay and regression

Three previously saved learned routers × two hard/soft modes × three
held depth/variable settings (4/8, 8/16, 12/16) ×32 fresh strict noncopy
quadruples = 576 model-arm quadruples per router. Each model invokes the
same frozen decimal cell with predicted literal selections, and separate
oracle values as diagnostic. Across dense+compact 4,608 actual candidate
free predictions, plus 4,608 oracle calls. Entire records (including
prompt, predicted operands, outputs and metrics) match exactly between
routers. Hard each 1,152/1,152 free exact, strict288/288; soft each
980/1,152, strict202/288. No optimizer updates in this replay and no
capability gain. Structured event IDs, roles, stack lifecycles and
decimal operation are provided; does not prove autonomous understanding.
New FP64 tests cover all three declared feature modes, forward/gradient
matching, reopened frames and reads interspersed with writes. Future
slots zero. Four tests passing, Ruff clean.

Reproduce:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.stream_state_efficiency.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.stream_state_efficiency.replay
PYTHONPATH=src:. python -m pytest tests/test_compact_frame_route.py
```
