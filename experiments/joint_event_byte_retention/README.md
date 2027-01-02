# Unified byte/event representation: matched transfer and retention

A single inherited from-scratch NumericSequence (809_constant, weight hash
in manifest) receives a 16-way learned event distribution from its causal
shared hidden state. A learned additive output projection consumes that
distribution during both training and inference. Zero-initialized projection
preserves the inherited logits exactly. All three arms have **34,066
parameters**, identical initial weights per seed, identical raw byte training
contexts/answers and old memory/correction/semantic examples. No parser,
event label, scope role, answer prefix or target length enters actual
free-scope inference.

Offline CPython tokenize supplies source labels: beginnings/continuations
of seven lexical event types, with other bytes class 0 (class 1 unused).
Auxiliary prediction is the event type of the **next** byte, not current
token reconstruction. Only real source windows receive these labels.
The source/answer loss remains next-byte loss; this is a controlled
representation objective, not an autonomous discovery of syntax. Byte-only
arm trains the same latent channel indirectly, shuffled arm has identical
class histogram and auxiliary compute but randomly permuted alignment,
aligned arm trains with actual lexical labels. Byte-only has lower aux
compute. Not a comparison to all possible event representations.

## Actual budget and panels

Two seeds (19123,19133), 80 AdamW steps ×3 arms each, total **480 updates**,
245,760 actual code byte targets, 11,100 CPython-generated scope answer
byte targets, 163,840 auxiliary lexical targets (aligned+shuffled).
Fixed equal source byte/exposure SHA within each seed. Each scope training
panel uses siblings/dispatch only, independent generated IDs and data seeds.
Held 32 strict causal/noncopy quads (8 per family: siblings, dispatch,
shadow, deep), 128 unique raw prompts, every arm actual autoregressive
generation with cap16. Total trained-model 768 prompt outputs, 192 strict
quad decisions. All were wrong; no hidden answer lengths or references.
Shadow/deep are unseen template families, not just held names.

Held code is three independent CPython source files (textwrap, ast,
statistics), 24 non-overlapping 128-byte windows each, 32-gram exclusion
against the seven language training modules. SHA256 for sources, selected
tensors and base weights in manifest. These are independent relative to
this inherited training stream, not a claim about all historical project
data. Old semantic/memory/correction assessments use same held tasks for
all arms (one-byte output supplied by task contract).

| 2 seeds, average BPB | textwrap | ast | statistics |
|---|---:|---:|---:|
| warm |3.58601|3.13075|4.06310|
| byte only |3.64531|3.16610|3.99263|
| shuffled event |3.63993|3.16322|3.98784|
| aligned event |3.64297|3.16474|3.99580|

Aligned lexical event accuracy 6,370/18,432 vs shuffled 4,423/18,432,
byte-only 673/18,432, majority class 3,936/18,432. Event supervision
learns a predictive lexical representation, but aligned BPB loses to
shuffled labels on all three held files in the two-seed mean. Mixed vs
byte-only, and both first files still regress compared to inherited warm.
The final **old semantic17/32, memory7/32, correction2/32** are identical
across all arms (warm18/32,6/32,0/32); this is no clear retention advantage.

Frozen bridge zeroing audit is separate from training; see replay JSON.
All six weight replays matched every metric and archived free output exactly.
Removing the additive bridge modestly improves mean BPB across all three
files in all arms, e.g. aligned 3.64297/3.16474/3.99580→
3.64161/3.16413/3.99478. This mechanism itself does not
provide meaningful semantic progress. Keep failed results, no default
change or promotion.

## Reproduce
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.joint_event_byte_retention.run --seed 19123
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.joint_event_byte_retention.run --seed 19133
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.joint_event_byte_retention.replay
PYTHONPATH=src:. python -m pytest tests/test_joint_event_byte_retention.py
```
