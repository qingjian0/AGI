# Learned raw-byte multigit binding through the unified reader

**Basis:** mainm 71c9b470a826d8ad8cb5d2f6e56c6ad945f99a49. The archived
309–313 series separated role/operation and learned segmented reads but focused
on modulo-10 operators and single-digit value heads. 314–317 verified long
numeric recurrence and learned symbol coordinates under given typed inputs.
This experiment connects raw ASCII input to that existing numeric recurrence
and the newer 113-parameter `UnifiedModel` episodic scorer without replacing
the unified training entrypoint. It is not an autonomous general parser.

## Implementation and scope

A trainable 256×7 byte-to-lexical-role head, and a 24×4 contextual span-role
head (1,888 weights total), start from randomly initialized weights. Span clock
merges adjacent bytes of a learned lexical kind; whitespace is a separator.
Contextual span features use preceding/current/following lexical kind.
The stage-one and stage-two labels are directly supervised; stage-two training
uses correct lexical kinds, not end-to-end gradients. Inference uses learned
predictions only, no regex/AST/answer oracle. The tiny grammar is explicitly
given: one or more unsigned decimal assignments ending with semicolons, then
two bound names and one +/− operator. No recursive expressions, signed input,
other alphabets or unseen operators. Unknown input bytes are rejected by an
explicit seen-training-byte gate; ambiguous roles and malformed syntax reject.
The exact name-equality feature, age feature (oldest=1, newest=0, matching existing train.py), mutable flag, and current
`numeric_cognition.Mapping.execute` operator are supplied prior structure.
Digit coordinates are supplied, not learned in this experiment. The test
suite also checks alternate supplied digit coordinates.

The default reader picks latest exact-name record. The optional callback uses
the existing `UnifiedModel.forward` and learned scoring, with one candidate
index per record; selecting a nonmatching index rejects. The model is trained
with binding supervision, not answer supervision. It is the same reader
architecture, with a separately trained binding checkpoint. Also directly evaluate
the previously jointly trained seed-0 HybridModel checkpoint without retraining
through the same callback. This supports reuse of its episodic scorer, not
end-to-end joint training of the new tagger or evidence of autonomous parsing.

## Frozen run configuration and held-out results

Seeds 271, 349, 503; 320 training programs per seed; training generator seed
equals run seed, fitting batch RNG +100000, reader batch RNG +300000,
test generator seed +90000. Two softmax heads trained for 240 SGD loop steps
per fit; same parameter shapes, labels, data, seeds and steps in no-context
ablation (neighbor columns zero, identical lexical learning). Reader 240 Adam
steps per seed, 32 supervised examples per update from the same programs.
All arms see identical held-out programs and explicit raw counterfactuals
(edit one digit of latest matching left-hand assignment, preserve format).
No paid compute, no external pretrained weights.
Each seed/regime 200 original-counterfactual pairs. Counts below sum all seeds;
denominator is all 600 pairs for each regime, rejection counts as failure
except for unknown-operator regime which requires refusing both.

| Regime | learned roles + fixed latest | learned roles + trained reader | no context | correct supplied roles | earliest exact-match baseline | existing seed-0 hybrid scorer (frozen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IID same syntax | 600/600 | 600/600 | 0/600 | 600/600 | 600/600 | 600/600 |
| names 7–12 bytes, values 9–32 digits, 5–8 assignments | 600/600 | 600/600 | 0/600 | 600/600 | 600/600 | 600/600 |
| above + novel whitespace + effective overwrite | 600/600 | 600/600 | 0/600 | 600/600 | 0/600 | 600/600 |
| unseen *, /, %, ^, ** (reject both) | 600/600 | 600/600 | 600/600 | 600/600 | 600/600 | 600/600 |

All 8 explicit negative controls (upper-case byte alphabet, unknown digit
symbol, split name, split number, undefined name, missing operator, nesting,
double equals) reject in all 3 seeds. The earliest baseline is a deliberately
naive similarity tie-break; the strong latest exact-match baseline matches
the learned reader, so there is **no claimed advantage over the correct
symbolic rule**. The no-context role gate rejects rather than answers wrongly.
OOD name widths are disjoint from training widths, test RNG is independent;
IID names not explicitly checked for exact disjointness. The long-value and
format generalization follow from supplied segment and arithmetic structure,
not proof of general language understanding. No general promotion.

Training losses and per-seed details in results.json. 3 seeds × 2 fits × 240 SGD
loop steps (two param-block updates per iteration), 720 reader Adam steps.
13 additional tests and full 55-test suite passed; Ruff passed on changed
sources/tests. All threshold/geometry controls are code-defined; no external
pre-registration or real-text benchmark in this experiment.

## Reproduce

Install repository train/dev extras, or equivalent NumPy, CPU PyTorch, pytest:
```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/raw_numeric_binding/run.py --output /tmp/raw_numeric_results
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```
The generated raw.jsonl contains 14,400 per-arm paired rows (same 2,400
independent test episodes shared across 6 arms), exact inputs and predictions.
The archive contains all six tagger weights, three reader checkpoints and
raw.jsonl. No single-task module should be mistaken for a unified AGI model.

Frozen existing checkpoint: `experiments/hybrid/weights.json` SHA-256 `4037cc9d400109b175108b72cbd16c8d665ac698bc26443fc0f4285c156181b7`; no reader update on this arm.

Integration follow-up: the binding adapter explicitly selects the shared
row scorer when passed a HybridModel, even if the number of records equals
the 256-byte vocabulary. A test forbids inadvertent byte-head dispatch at
that width; numerical generalization beyond the tested assignment counts
has not been established.
