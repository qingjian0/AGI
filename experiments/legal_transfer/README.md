# Continual adaptation to license text

Run `PYTHONPATH=src:. python -m experiments.legal_transfer.run` on Linux
with CPU PyTorch, CPython 3.12 and /usr/share/common-licenses installed.
Start from the joint replay checkpoint in continual_stdlib. Adapt to
Apache-2.0 and GPL-3. Evaluate CC0-1.0 and MPL-2.0 after excluding
10-byte contexts found in adaptation documents. This is a shift to legal
text, with shared license vocabulary and templates. The source hashes
identify the exact system files used. Old code retention uses previously
seen windows. Graph and rule tests are synthetic.

Three seeds, 100 Adam steps, 64 new examples per step in new-only.
Replay uses 48 new and 16 old examples plus optional graph and rule
losses. All arms share one initial checkpoint. Extra cognitive losses
increase compute. No checkpoint is promoted to the default model.
