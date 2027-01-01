# Shared memory with task-specific write gates

The optional `agi_ai.writer_core.WriterCore` preserves Core's full-width
memory and read operation. It compares the original writer, a pool of three
writers with averaged logits, and one writer selected by the supplied task ID.
The route is an oracle task label, not a learned router. All modes store
29,232 parameters; the base does not use the extra writer parameters.
The pool and task modes use different amounts of computation and effective
capacity. No change is made to the default Core.

## Reproduce

From the repository root with CPU PyTorch and training dependencies installed

```bash
PYTHONPATH=src:. python experiments/writer_bank/run.py --seeds 5 --steps 100 --weights-dir experiments/writer_bank/weights
PYTHONPATH=src:. python experiments/writer_bank/run.py --seed-start 5 --seeds 5 --steps 100 --output experiments/writer_bank/confirmation.json
```

Each seed runs three single-task arms and one joint arm per mode. Training
uses 32 examples per task per step. Evaluation uses capacity.py byte
windows, synthetic graph and rule episodes, plus raw_numeric.py and
cognition.py byte windows. These files are separate from the training
file state.py but share repository style and may contain similar code.
Hashes and raw per-seed counts are in the result files. Saved weights are
seed-zero joint models. Load with `WriterCore(24, mode)` and
`model.load_state_dict({k: torch.tensor(v) for k,v in json.load(f).items()})`.

The writer class was moved into the package after the initial runs.
All 12 seed-zero rows were reproduced exactly after the move.

## Joint results

| Mean | Base | Pooled | Task |
|---|---:|---:|---:|
| Discovery seeds 0–4, byte BPB ↓ | 3.7180 | 3.7161 | 3.3424 |
| Discovery graph depth 3 ↑ | 40.74% | 41.56% | 44.30% |
| Confirmation seeds 5–9, byte BPB ↓ | 3.6905 | 3.7133 | 3.3548 |
| Confirmation graph depth 3 ↑ | 38.87% | 38.91% | 46.25% |
| Confirmation graph depth 6 ↑ | 13.98% | 14.96% | 19.92% |
| Confirmation raw_numeric BPB ↓ | 4.8600 | 4.8861 | 4.4795 |
| Confirmation cognition BPB ↓ | 4.6384 | 4.6618 | 4.1612 |

Task routing improved byte BPB on all ten seeds. Graph depth 3 improved
on average, with individual regressions. Depth 12 remains near zero.
The task identity is supplied at evaluation, and the byte panels are
from the same repository. These results do not demonstrate autonomous
routing, independent-domain transfer, or general reasoning. Next test
learned routing and matched compute on independently sourced data before
making the task writer the default.
