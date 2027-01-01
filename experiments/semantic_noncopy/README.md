# Noncopyable numeric behavior with shared latent magnitude supervision

## Hypothesis and protocol

Can the shared byte model learn numerical relations that transfer to actual uncued answer generation when a pure prefix-copy mechanism cannot possibly produce the required answer? This experiment starts both arms from the same random initialization for each seed, using the existing recurrent/delta `UnifiedSequence` core (29,409 parameters) with a 33-parameter training-only scalar head. No pretrained weights, arithmetic interpreter, parser, output mask or answer length enters neural inference.

Training labels are generated offline by actual CPython calls to operator.add/sub/mul/floordiv/mod; the prompt contains each real API's first docstring line and the generated call. Each counterfactual pair reverses the two digits of the first operand, preserves the exact multiset of prompt bytes, changes the true result, and requires at least one output digit absent from **each respective entire prefix**, independently of the final newline. This rejects a pure byte-copy solution but selects a biased subset of possible calls. Math.comb/perm are held API families; their docstrings and actual calls are provided at evaluation, not their source implementations. Long-input panels contain three-digit first operands; training has only two-digit first operands. All training prompts are disjoint from the fixed held prompts. This is a bounded synthetic call grammar invoking real APIs, not general mathematical or language comprehension.

Both arms process identical 240 AdamW steps per seed (307, 311), 12 paired-call rows (six pairs) + four real CPython language windows per step. Each seed samples from 240 distinct train calls (24 pairs per family), so exposure includes repeats; the train data are not a large corpus. Both arms use the same forwards and backwards and 29,442 total parameters. The control's scalar gradient coefficient is zero. Candidate objective:
$$
L=L_{byte}+0.5 L_{code}+0.25[L_{Huber}(m,\log(1+y))+
\operatorname{softplus}(-\operatorname{sign}(y_a-y_b)(m_a-m_b))].
$$
The scalar head reads the shared causal hidden state at the last prefix byte only; true answer bytes never influence that state (tested by suffix perturbation). It is not used during output generation. Both arms generate raw bytes independently for up to 12 steps or newline, with no gold-length cue or candidate selection. Exact includes the newline.

## Actual free CPU results

960 optimizer updates; 11,520 numeric-call exposures and 491,520 real code target bytes across four arms, 33,402 answer-target bytes. Four archived checkpoints restore strictly; SHA256 recorded. One fixed test set comprises 288 rows (144 pairs): 120 same-family, 120 longer-input, 48 unseen API family. Repeated evaluations across seeds are not independent test examples.

| Seed | Objective | Same-family exact /120 | Longer /120 | Unseen API /48 | Held code BPB |
|---|---|---:|---:|---:|---:|
| 307 | NLL | 5 | 3 | 0 | 3.59395 |
| 307 | magnitude | 8 | 4 | 0 | 3.59260 |
| 311 | NLL | 5 | 6 | 0 | 3.56691 |
| 311 | magnitude | 8 | 5 | 0 | 3.63538 |

Both paired-complete scores are 0/144 for every arm. Macro (unweighted family mean) answer BPB on unseen APIs worsens 6.1613→6.7777 and 6.9501→7.9377. A parsed nearest-training-input baseline (stronger information, not neural runtime) gives 17 and 16 exact main-panel outputs per seed, above both neural arms; known exact API execution gives 288/288. Pure prefix-byte copying cannot produce a correct output by construction, so its zero is an impossibility control, not a useful competitive baseline.

Scalar order correctness increases 63→131/144 and 67→115/144 despite free generation remaining poor. A shortcut comparing only the first operand achieves 129/144, independently of computing results. Therefore scalar supervision largely reveals a monotonicity shortcut rather than computation. A post-hoc balanced additional modulus panel swaps the units digit across operands, preserving the byte multiset, and uses three-digit first operands (48 prompts, 24 pairs; 12 each where larger first operand predicts correctly/incorrectly). The first-operand order baseline becomes 12/24 by design. Scalar order 12→14/24 and 15→12/24, free exact 10→12/48 and 12→15/48, paired 0→0/24 and 1→1/24. This is a diagnostic, not a pre-registered promotion gate; individual prompts may overlap the other long-input held panel but not training. Other train API families did not supply enough strict balanced pairs under this construction.

Additional old one-byte tasks: Boolean held 29→63/128 and 1→20/128, memory and correction remain 0/128 with both arms. Code was learned jointly, not inherited; held code BPB is a competing capability measure, not an old-checkpoint retention claim. Novel byte generation itself is not the issue: candidate outputs include a previously absent digit in 249 and 244 of 288 prompts, but exact output remains poor. This candidate is **not promoted**. Further work should remove monotonicity shortcuts by sampling relationships and counterfactuals with balanced operand changes and should learn actual arithmetic structure; the result does not support general AGI improvement.

## Reproduce

```
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.semantic_noncopy.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.semantic_noncopy.diagnose
PYTHONPATH=src:. python -m pytest tests/test_semantic_noncopy.py
```

`results.json` contains exact raw held prompts, outputs in hexadecimal and reference answers; `diagnostic.json` records source document hashes, checkpoint validation, old-task metrics and shortcut stress test. Tests verify actual noncopyable pairs, disjoint prompts, causal independence of the scalar head from future bytes and gradient connectivity to the shared byte embedding.
