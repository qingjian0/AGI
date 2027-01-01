# Does on-policy sequence contrast repair free generation?

The previous prefix-copy model ranked some true strings over changed-answer alternatives, yet did not freely generate complete answers. This continuation starts both arms from exactly the same archived 30,080-parameter `copy31.npz` (one inherited initialization; two independent continuation data seeds). No external model or new parameters are introduced.

For a prompt `p`, target `a`, and its current greedy error `g`, define `s(a)=mean_t log P(a_t|p,a_<t)`. Both arms optimize the same answer NLL plus byte/code, Boolean, memory and correction replay. The on-policy arm additionally minimizes `0.4 * softplus(0.5+s(g)-s(a))` on errors only. The NLL control generates its own trajectories and evaluates the same score computation, but gives that term zero weight. Model-produced trajectories are discrete, detached and regenerated each update; their generation lengths and contents may diverge. Same examples, same update count, same architecture, comparable but not exactly equal FLOPs. This objective is a limited sequence-level ordering test, **not** reinforcement learning from unrestricted environmental feedback. Mean log probability can mask length biases.

Training queries use allowlisted actual CPython string functions with short and longer random strings; pairs differ in answer despite identical input byte multiset. Demo and query calls in evaluation are excluded from continuation training. The first inherited training seed's query/demo calls are reconstructed and excluded from the fresh panels. Evaluation comprises new calls to train families, longer new calls, held operator/path families, and independent actual API behavior from the existing `independent_semantics` generator. The latter family exposure in other historical project runs cannot be certified for all historical models. No answer candidate, result length or parser is used during free decoding. Training rollouts have a fixed 16-byte budget, evaluation 24, stop on emitted newline; exactly wrong or unfinished outputs count as failures. The teacher-forced paired rank is a diagnostic, not a measure of free generation. Old short memory/Boolean/correction `greedy_exact` in the inherited repository uses the masked target length; those are only historical fixed-span diagnostics. The language metric is source-separated held-code BPB.

Reproduce with free CPU and project training dependencies:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.copy_sequence_risk.run
PYTHONPATH=src:. python -m experiments.copy_sequence_risk.summarize
PYTHONPATH=src:. pytest tests/test_copy_sequence_risk.py
```

`results.json` stores raw output bytes, exacts, rank, loss curves, runtime, hashes and reload checks. `summary.json` includes prefix survival and termination, to diagnose early error vs failed stopping. Training checkpoints are compressed NumPy state dicts; no executable pickle. Results of this deliberately small, generated-call study cannot establish natural language understanding, general code execution or AGI. A negative outcome should not be hidden or promoted to the default model.

## Actual results (two continuation data seeds, same inherited checkpoint)

320 AdamW updates total, 1,280 on-policy/control greedy training attempts, 4 reloaded checkpoints, 3 regression tests. Evaluation panel repeated across both training seeds, so totals are model-case evaluations, not twice as many independent source calls.

| Metric | Inherited | Matched NLL | On-policy ranking |
|---|---:|---:|---:|
| New same-length train-family exact /120 | 0 | 3 | 4 |
| New longer train-family exact /120 | 0 | 2 | 1 |
| Held family free exact /72 | 0 | 0 | 0 |
| Held family exact changed-answer pairs /36 | 0 | 0 | 0 |
| Independent API free exact /48 | 0 | 0 | 0 |
| Held teacher-forced paired rank /36 | 10 | 22 | 22 |
| Held answer BPB (mean across seeds) | 2.63434 | 2.50010 | 2.39968 |
| Held matching prefix fraction | .18541 | .29027 | .268997 |
| Held generated newline /72 | 34 | 28 | 34 |
| Held code BPB | 3.97975 | 3.87180 | 3.88294 |

NLL and ranking arms produced 6 and 4 exact training rollouts respectively out of 640 each. The rank arm reduces held BPB both seeds but does not beat the NLL arm in held paired rank and has *worse* mean prefix survival. A broad increase in teacher-forced likelihood is insufficient to repair self-generated errors. A separate fixed-width-4 cumulative-likelihood beam diagnostic on the first paired query in each of five same-family and three held-family panels (16 prompts, seed311) gave 0/16 correct for all three models; even the after-the-fact oracle diagnostic of whether the reference appeared anywhere in the beam is 0/16 for each. No reference was used by search. This small test does not rule out all search methods, but it provides no support for simply widening this beam. Run `python -m experiments.copy_sequence_risk.beam_diagnostic` after generating checkpoints. **Do not promote this objective to the default model.**
