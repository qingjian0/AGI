# Input-conditioned write routing

The optional `agi_ai.auto_writer.AutoWriter` selects write gates from
observed symbol pairs. The router receives mean normalized key and value
embeddings, followed by a two-layer MLP and softmax. It mixes writer
logits before the sigmoid and learns only through the joint task losses.
No task ID is passed to the router. The evaluator still selects task
heads and supplies the task-specific inputs. The default Core is unchanged.

## Reproduce

From the repository root with CPU PyTorch and training dependencies installed

```bash
PYTHONPATH=src:. python experiments/auto_writer/run.py --seed-start 20 --seeds 5 --weights-dir experiments/auto_writer/weights
PYTHONPATH=src:. python experiments/auto_writer/run.py --seed-start 25 --seeds 5 --output experiments/auto_writer/confirmation.json
```

Each seed trains base, pooled, oracle task-ID and automatic routing models
for 100 Adam steps, batch 32 per task. Hard routing is an inference-only
ablation of the soft model. Routing accuracy is diagnostic, using a
permutation fitted on a separate calibration panel and tested on fresh
episodes. It is not a training objective. The checkpoint is seed 20.
After moving the class into the package, all four seed-20 result rows
were reproduced exactly and the saved checkpoint was reloaded and checked.

## Confirmation, seeds 25–29

| Mean | Base | Pooled | Oracle | Auto soft | Auto hard |
|---|---:|---:|---:|---:|---:|
| Byte BPB ↓ | 3.6057 | 3.6102 | 3.2683 | 3.3395 | 3.3508 |
| Graph depth 3 ↑ | 45.16% | 47.11% | 48.55% | 46.64% | 47.07% |
| Graph depth 6 ↑ | 16.02% | 18.20% | 19.84% | 18.63% | 19.06% |
| Rule ↑ | 99.88% | 99.96% | 99.12% | 99.61% | 98.09% |
| raw_numeric BPB ↓ | 4.9825 | 4.9863 | 4.5269 | 4.6322 | 4.6262 |
| cognition BPB ↓ | 4.6145 | 4.6257 | 4.1749 | 4.2241 | 4.2267 |

Soft routing improved byte BPB versus base on all ten seeds (20–29).
The router adds 1,667 parameters to the writer bank, so this is not a
parameter- or FLOP-matched comparison. The byte files share repository
style. Depth-12 graph accuracy remains below 1%. Task-ID-free routing
does not imply task-ID-free head selection or general intelligence.
The route depends on the whole supplied sequence; streaming and masked
carry are outside this prototype. The hard gate is not differentiable.
Keep soft routing optional pending independent-source and matched-budget
validation.
