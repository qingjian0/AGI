# ASC-0 · Adaptive Self-Constructing Cognition

First isolated candidate: recurrent object memory. Run from the repository root
with Python 3.11+ and NumPy (recorded CPU run, NumPy 2.3.5):

```sh
PYTHONPATH=src python experiments/asc/run.py
```

This regenerates results.json. Each seed starts from scratch. To restore the
trained parameters, construct ObjectMemory(row["seed"]) and assign
model.logits[251:253] = row["opcode_logits"]. Only those six logits train.

Each presegmented byte triple supplies an opcode, destination address and
operand. The shared write rule mixes literal byte, previous contents of the
operand address, and prior destination. Reads precede writes. Zero mass
represents an uninitialized slot. Values are subdistributions, so the mass
on the correct byte is not a calibrated confidence. Training uses only
final-byte negative log likelihood and manual backpropagation through time.
Addressing, event boundaries, execution order, candidate writes and query
are given. No parser, autonomous operation invention or general language claim.

## Exploratory results

Seeds 13/29/47, 120 SGD steps each, batch 32, rate 0.5, depth 1–4.
Names and values use 0–119 for training and 128–247 for evaluation.
Each chain copies to a fresh destination then overwrites the source.
The query asks for the last destination or the overwritten first address.
At evaluation both members must be right after changing the initial byte.
Intervention replaces the first stored value and replays the unchanged suffix.

All five depths (1, 4, 12, 48, 96) scored 384/384 each for paired answers,
snapshot intervention and overwritten source. Mean correct-byte mass falls
from 0.980 to 0.413. The chain endpoint alone admits a first-value shortcut.

After inspecting the first pilot, added a mixed diagnostic and changed the
intervention value to a 60-position rotation inside the held alphabet.
The mixed panel initializes 8 slots, then performs 64 random writes (65%
copies, including self-copies) and queries a random slot. Across three seeds:
learned gates 384/384, first value 6/384, always literal 153/384.
An exact interpreter with known opcodes supplies the labels and is perfect
by construction. These weak controls exclude specific shortcuts only.
No comparison with the sequence models or independently frozen confirmation.
The dense state costs 256 x 256 floating-point entries per example.
Next challenge: infer addresses and event boundaries from raw bytes.
