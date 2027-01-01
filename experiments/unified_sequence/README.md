# Unified raw-byte sequence candidate: real code and behavioral supervision

This experiment follows the project goal correction: replace externally
selected task heads and pre-parsed pair interfaces with **one** shared
byte embedding, causal recurrent state, memory/context block and decoder.
Delta memory is learned by task error, using a triangular block solve of
the ordered delta updates. The baseline substitutes a second GRU at
nearly identical parameter count, 29,376 versus 29,409 (+0.11%).
No weights or answer machinery from external pretrained models.

Training starts from random parameters. Seven CPython stdlib modules
supply 343,083 overlapping candidate windows, sampled with replacement.
Three held modules, with a strict 32-byte substring overlap exclusion,
contain 88,331 eligible windows. The actual sampled language supervision is
153,600 bytes per seed and arm, not the number of unique bytes. The
three answer tasks are generated trusted real API calls to Boolean outputs
(disjoint train/held method families), and synthetic memory and revision
episodes with distractors and random revised/query keys. All four tasks
use the same model inputs/outputs. The Boolean tasks have fixed prompt
formats and surface shortcuts; see the independent dataset audit.
No hidden answers or AST roles are passed to the model.

Three paired seeds, three arms, 150 AdamW steps each, batch8 per task,
128 byte context, CPU 1 thread; 1,350 actual optimizer updates.
Two joint arms share all data and target-byte exposures. Language-only
uses the *same* language samples and optimization step count but does not
execute the other three tasks, so it is not equal total compute. The
joint loss averages the four task-specific target losses; this deliberately
does not equate one-byte answer supervision with 128 language labels.
Actual exposure and training curves saved, first seed weights loaded in
fresh model and scored identically. No test tuning.

| Model | Held code BPB | Unseen Boolean correct /96 | Memory /96 | Revision /96 |
|---|---:|---:|---:|---:|
| GRU joint | 3.9405 | 42 | 33 | 23 |
| Delta joint | 3.8991 | 44 | 36 | 31 |
| Delta language only | 3.3860 | 0 | 0 | 0 |

All answer scores use greedy completion without teacher truth fed back,
not only teacher forcing. Here most answers are one byte. The independent
source+call exact and counterfactual results must be considered separately.
Joint learning improves memory/revision only modestly; default model
is not promoted. Unseen API decisions are below balanced random accuracy,
and language-only remains substantially better on code. The delta candidate
is a useful single-model engineering starting point, not evidence of
autonomous language semantics, positive transfer, lifelong learning or AGI.

Reproduce:
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/unified_sequence/run.py --steps 150 --batch 8 --context 128 --width 32
PYTHONPATH=src pytest tests/test_unified_sequence.py tests/test_sequence_data.py tests/test_unified_sequence_training.py
```

See `results.json` for per-seed counts/curves and exact source hashes.
No new course numbering and no default architecture replacement.
