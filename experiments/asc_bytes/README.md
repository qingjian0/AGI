# ASC-1 · supervised byte reader and snapshot copies

From repository root, Python 3.12 and NumPy 2.3.5, CPU:

    PYTHONPATH=src python experiments/asc_bytes/run.py

This regenerates results.json, including all learned reader cells and the
two gate vectors loaded from ../asc/results.json. No gradient updates to ASC-0.
Example using the saved reader:

    import json
    from pathlib import Path
    from agi_ai.asc_bytes import predict

    row = json.loads(Path("experiments/asc_bytes/results.json").read_text())[0]
    value = predict(b"aa=3; ab=aa; aa=7; ?ab", row["reader"], row["opcode_logits"])
    print(chr(value))  # 3

## Mechanism and priors

Inference consumes bytes, without supplied event boundaries. Training gives an
action for every byte. The transducer learns a deterministic table from
(previous non-space action, byte) to next action. Missing or conflicting cells
abstain. Fields are assembled by hand; exact span equality binds addresses.
Digits are single ASCII bytes. The grammar, action vocabulary, field-to-opcode
mapping and execution order are supplied. This is not a syntax validator.
Use only generated valid inputs. Soft ASC-0 writes are hardened by argmax
and executed on a sparse dictionary. This changes semantics and does not
establish improved confidence or equivalence to the dense model.

## Exploratory run

Seeds 13, 29, 47. Each learns 77 cells from 512 labeled programs (256 pairs,
depths 1–4, two-letter names). Evaluation uses the same alphabet with unseen
names. Six-letter chain names share the prefix aa. Each pair changes only
the first copy source. Later overwrites must leave the copied value intact.

| Panel | Result across seeds |
|---|---|
| Depth 1, 4, 12, 48, 96 | 192/192 pairs both correct at each depth |
| First-byte binding or live aliases | 0/384 individual answers each per depth |
| Replace semicolon with unseen vertical bar at depth 4 | 384/384 abstentions |
| Random writes and queries | 768/768 correct vs 152/768 last literal |

The random panel was added after seeing chain scores. It uses 8 initialized
four-letter names, 64 updates (65% copies), and a random query. Seeds vary
the data; deterministic learned tables may coincide. Controls are deliberately
weak. Correctness on this restricted language follows from sufficient coverage
of a small supervised transition table and explicit execution priors.
No claim of autonomous parsing, neural transfer or superiority to other models.
