# Shared decoder: frozen-teacher probability preservation

Run from repository root with `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.cognition_retention.run`.
Starting from the persisted seed-151 delta-joint UnifiedSequence (29,409 parameters), reinitialize AdamW identically per arm and adapt on new synthetic correction episodes. Every arm observes the exact same old code/Boolean/memory replay and correction batches for a given data seed. Three data seeds (257, 263, 269), 40 updates per arm, 4 arms: 480 actual optimizer updates. This is not three independent model initializations. The inference model is unchanged and runs one shared causal byte decoder, without a teacher, task head or runtime parser.

Compare ordinary interleaving (four old vs eight correction examples per task, old CE coefficient 0.5), stronger old-supervision replay (old CE coefficient 1), and two variants of stronger replay plus temperature-2 KL to the frozen initial teacher. The reliability-gated candidate preserves only old replay distributions whose top prediction matches the replay label. This is an externally defined training criterion, not an autonomous knowledge signal. Frozen teacher probabilities are calculated only for train replay. No held examples are used for adaptation. KL arms pay additional teacher inference/cache/optimization costs; do not claim identical compute.

Held sources are the existing independent CPython modules with the 32-byte overlapping-gram filter. Held semantic labels and memory/correction variants use previously documented distinct-family evaluation. The additional independent semantic test is the existing real CPython source-plus-call and changed-output matched-pair panel, not the Boolean synthetic generator. Each seed includes 18 source-plus-call direct outputs and 48 binary comparisons, from three function families. Direct generation requires complete exact output including newline.

| Mean BPB, lower is better | Warm | Ordinary interleave | Strong replay | KL | Reliability-gated KL |
|---|---:|---:|---:|---:|---:|
| Held code | 3.9719 | 3.9141 | 3.9094 | 3.9225 | 3.9231 |
| Boolean semantic | 1.6406 | 1.9401 | 2.0029 | 1.8253 | 1.8279 |
| Memory | 2.6411 | 2.5562 | 2.5490 | 2.5596 | 2.5634 |
| Correction | 2.7603 | 2.6215 | 2.6261 | 2.6525 | 2.6528 |

| Total exact / 192 for synthetic tasks | Warm | Ordinary interleave | Strong replay | KL | Reliability-gated KL |
|---|---:|---:|---:|---:|---:|
| Boolean semantic | 74 | 74 | 77 | 76 | 76 |
| Memory | 56 | 58 | 61 | 62 | 59 |
| Correction | 58 | 65 | 64 | 62 | 62 |
| Independent direct / 54 | 0 | 0 | 0 | 0 | 0 |
| Independent binary / 144 | 70 | 72 | 73 | 74 | 72 |
| Independent binary both-correct / 72 pairs | 0 | 1 | 2 | 3 | 0 |

All arms improve held code BPB from warm. KL mitigates Boolean semantic deterioration relative to strong replay but still worsens it relative to warm and does not improve semantic exact over strong supervised replay. Strong replay and ordinary interleave are superior on code or correction. Reliability gating offers no consistent benefit over all KL and harms paired binary accuracy. No actual independent direct semantic answers are correct. No promotion: this is a weak-checkpoint retention result, not semantic understanding or original mathematical optimality. Distinct CPython modules are still one ecosystem; the synthetic stages use fixed task grammar and the retained model saw similar recovery tasks before. An equal-compute study with fresh initializations and genuinely new semantic skills remains necessary.

Four seed-257 model weights are saved as compressed arrays and reloaded for exact synthetic held metric reproduction. Full per-seed results include checkpoint and source hashes, target counts, teacher-correct counts, training and cache times, independent family-wise outcomes and training curves.
