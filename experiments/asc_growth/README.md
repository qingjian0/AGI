# ASC-4 · bounded propagation induction

Run from repository root with Python 3.12 (CPU, standard library):

    PYTHONPATH=src python experiments/asc_growth/run.py

Rebuilds results.json and skills.json. Restore a per-environment rule with
Propagation(**json.loads(path.read_text())["2"]).execute(probe). The caller
selects the environment ID. No automatic cross-environment routing.

The ASC-2 seed grammar is inferred from one demonstration. ASC-3 uses two
active probes and one challenge. ASC-4 independently filters the same
seed family on new observations. It only emits a new rule after eliminating
the old family. Given typed ASC-3 Probe objects, it searches two supplied
monotone radius parameters (literal and copy writes) by doubling and bisection.
Reaching depth 16 without a cutoff causes abstention. This is a hand-designed
extension, not invention of primitives, raw-byte parsing or gradient training.
A declined extension does not imply the original family was wrong.

Reference simulation walks ancestors. Learned execution propagates through
child sets. Both assume initialized acyclic references. Each fit uses digits
0/1, then 12 checks using 2/3. Trace rows are [copy, depth, ASCII answer].
After serializing, reload for scoring on 288 programs per setting: seeds
13/29/47, 16 variants, depths 2/5/12/24/48/96, digits 4–9, renamed nodes,
a branch and a detached/replaced link. Reused seeds and identical panels
across settings are paired measurements, not independent discovered laws.

| Literal/copy radius | ASC-3 correct/wrong/reject | ASC-4 calls | Reloaded correct/wrong/reject |
|---|---|---:|---|
| 1/1 | 0/0/288 |38|288/0/0|
| 2/2 |66/222/0|42|288/0/0|
| 3/7 |104/184/0|44|288/0/0|
| 8/4 |108/180/0|48|288/0/0|
| 15/15 |171/117/0|50|288/0/0|
| 19/19 |176/112/0|6|0/0/288|
| 3/7 except ASCII 51 |104/184/0|24|0/0/288|
| 3/7 except ASCII 57 |92/196/0|44|0/0/288|

The extra law switches both radii to zero for the exception digit.
The original validation missed digit 9: 267 correct, 21 wrong (before_coverage).
After inspecting this failure we added 20 one-hop checks across both write
types and all digits, including evaluation digits. These reject the entire
exception environment, not just bad outputs. This post-hoc panel is not
independent confirmation. Costs count observation calls excluding the common
demo. No equal-budget superiority claim. Deeper conditional laws can still
evade these checks. No automatic discovery of the exception condition.
