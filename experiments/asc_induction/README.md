# ASC-2 · outcome-supervised byte program induction

Run from the root with Python 3.12 and NumPy (ASC-1 comparison):

    PYTHONPATH=src python experiments/asc_induction/run.py

CPU pilot, no pretrained model or optimizer. Results include the selected
rules. Restore a rule with Rule(*(bytes([b]) for b in marks.encode()),
reverse, aliases, first), then use predict(data, rules, reassign=True)
for the full search arm. Default predict pins familiar punctuation.

Only raw byte strings and final digit answers reach fit. Search evaluates
48 hypotheses: six punctuation roles permutations times two assignment
directions, snapshot vs live references, and first vs last write.
The grammar (assignment list then query), exact alphabetic names, whitespace,
single ASCII digit literals, three punctuation symbols and interpreter
are supplied. This is a separate symbolic candidate; no ASC-1 reader labels
or ASC-0 neural gates enter its fit. ASC-1 only serves as a frozen control.

Seeds 13, 29 and 47, 64 training examples per seed and direction, each
direction fitted separately. Copy then overwrite distinguishes aliases.
Without that overwrite, two hypotheses survive. The adjacent control
overwrites an unrelated variable so first-write semantics remain identifiable.
At inference full search tries all six symbol permutations, skips mappings
invalid under every rule and requires agreement among remaining outputs
(including abstentions). No answers are used to select mappings.

Each random panel has 8 initialized names, 64 updates and a random query.
Names grow from one to five letters. Each cell counts correct out of 384
(3 seeds x 2 directions x 64). All other outcomes were abstentions.

| Format | ASC-1 | Fixed | Pin familiar | Full search |
|---|---:|---:|---:|---:|
| Original |192|384|384|384|
| New separator |0|0|384|384|
| All marks new |0|0|384|384|
| Swap familiar marks |0|0|0|384|

ASC-1 was trained only on forward syntax and solves 192/192 forward original.
The same underlying programs are reused across directions and formats.
The first exploratory run used letters outside ASC-1's training alphabet:
it rejected even original inputs. We restricted names to a–h and added full
reassignment after seeing pinned failures. These are development results,
not independent confirmation. Reassignment assumes valid programs in this
grammar; malformed inputs may be reinterpreted. No robustness claim.

At 96 copies with source overwrite, full training gives 384/384 correct.
Removing source overwrite from training leads to 384/384 abstentions
on that panel. The system cannot invent new grammar productions or
discover operations outside the supplied family.
