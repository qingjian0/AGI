# ASC-8 — Learn and reuse a modular expression

Run `PYTHONPATH=src:. python experiments/asc_extension/run.py` with Python 3.12. Uses ASC-7's training split, endpoint oracle and held-out planner checks. Stages report [name, expressions scanned, distinct behaviors consistent with earlier observations]. Selection and eight fresh training checks share a 24-transition budget. Each measurement costs four endpoint probes. Seed 42 fixes audit order.

The extension family is hand-designed after ASC-7 failed on the source task. Search fits modulus 2..16 and coefficients 0..2 for xy, x, y, copy and bias. Only the resulting program is saved and reloaded. No new primitive is invented. Transfer targets deliberately wrap that program with gap, max or addition. Each task starts with empty observations.

- cold allows standalone polynomials and declines all three transfers.
- full also enumerates every polynomial with one outer operation, including the warm solutions.
- warm tries the learned macro and 24 wrappers after base search. It scans 676 entries per task versus 95,421 for full, counting repeated entries across stages. This excludes library construction, grammar generation and per-entry evaluation cost. Counts are not timing measurements.
- Both full and warm solve all 1,080 transfer episodes. Warm uses 152 probes versus 164 full. Including 52 source probes makes warm more expensive for these three tasks if the source is learned solely for transfer.

The negative quadratic control is rejected. The three ASC-7 positive controls still resolve at the base stage. Audits can miss unseen exceptions. Results cover one deterministic digit split only.
