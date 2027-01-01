# Continual adaptation with teacher distillation

Run `PYTHONPATH=src:. python -m experiments.distill_transfer.run`.
Requires CPU PyTorch, CPython 3.12 and Linux common-licenses.
The frozen teacher is the continual_stdlib joint replay checkpoint.
Compare joint replay with an additional KL loss against the teacher
on old code. Three adaptation seeds, 100 Adam steps each. Legal text
training uses Apache-2.0 and GPL-3. Evaluation uses CC0-1.0 and MPL-2.0
with overlapping training contexts excluded. Source hashes are recorded
in results.json. Old code scores use a fixed sample of seen windows.

Distillation adds compute. Graph and rule tasks are synthetic. Results
share a single initialization. The experiment does not establish general
semantic understanding.
