# Learning from observed changing-world experience

Run on CPU, with the existing randomly initialized and jointly trained delta
checkpoint in `experiments/unified_sequence/delta_joint.npz`:

    PYTHONPATH=src:. python -m experiments.experience_cognition.run
    PYTHONPATH=src:. python -m experiments.experience_cognition.reference
    PYTHONPATH=src:. python -m experiments.experience_cognition.diagnostic

The four-state, two-action environment samples arbitrary deterministic
transition tables. The model sees shuffled-in-order observations from an older
world, a context boundary, current observations, then a byte-level query.
No table tensor, task head, parser, supplied latent state, or external answer
routine is used during neural inference. Each world's transition table is
assigned by SHA-256 to train or held, for both old and current worlds.
Training covers 1–2 steps; held panels also test 3–4 steps, action selection
between two paths, incomplete evidence (`?` conservatively means insufficient
or no unique plan), and pairs differing only by swapping visible outcomes with
the same prompt-byte multiset and different correct answers. Action selection
contains a real imbalance toward `?`; compare majority counts.

Compare the same inherited initial parameters and paired training samples,
code rehearsal, optimizer steps and byte counts, changing only the assignment
of observed current outcomes. The scrambled arm preserves byte multiset and
original target, deliberately corrupting the input/output relationship.
The strong explicit parser reference has exactly the same observations and
can solve every evaluated task by construction; it is a rule-based comparison,
not learned cognition. The visible-output mode and old-world answers are
additional baselines, and majority uses held labels only as a diagnostic.
This is a controlled simulation, not evidence of general semantic reasoning
or autonomous causal structure discovery. A single correct prediction
does not establish dependence on observations; both-correct intervention pairs
are the stronger diagnostic. The first seed further evaluates changed-world
cases with and without stale history. Removing stale text also changes prompt
length/layout and is therefore only a sensitivity diagnostic.

Three data seeds, one inherited neural initialization. Each arm performs
150 AdamW updates with 24 synthetic answer bytes and 1,024 CPython training
target bytes per step. Full task, source hashes, counts, model weights and
held task results are recorded. No paid compute or pretrained external model.

## Actual results

900 optimizer updates, 21,600 synthetic answer bytes and 921,600 code
target bytes across both arms and three paired seeds (not unique code bytes).
Every seed has 3,485–3,501 distinct current training worlds among 3,600
episodes. The scrambled control changes 3,556–3,557 prompts, and changes
the interpretation's correct output in 2,035–2,046 cases, per 3,600.
Counts below aggregate three 128-example held panels (384 examples).

| Panel | Observed | Scrambled | Explicit same-information parser |
|---|---:|---:|---:|
| 1-step | 123 | 124 | 384 |
| 2-step | 149 | 147 | 384 |
| 3-step | 167 | 165 | 384 |
| 4-step | 143 | 142 | 384 |
| 2-step action choice | 189 | 187 | 384 |
| 4-step action choice | 230 | 239 | 384 |
| Incomplete evidence | 71 | 72 | 384 |
| Both correct, altered outcome pair | 7 | 7 | 384 |

The exact paired count is equally poor (1.82%); predictions change in
51/384 vs 52/384 pairs. The visible-mode baseline beats both on all
complete forward panels (178, 180, 186, 176). The incomplete-evidence
panel requires 242 abstentions, but observed gives only seven
(four correct) and scrambled only twelve (six correct). Four-step action
choice is below majority's 262/384. The code held BPB warm 3.87106
improves to 3.47960 / 3.47897 with matched replay. This is attributable
to code training, not causal competence. The first-seed diagnostic
conditions on a changed output after an environment shift: for 4-hop
the clean model follows current 39/101 and stale 25/101, versus
scrambled current 39/101 and stale 24/101. No evidence for robust
causal understanding, refusal, planning, or improvement from correct
evidence over corruption; **do not promote**.

**Split caveat from independent audit:** original clean training tables and
all answer-label worlds are disjoint from held by hash. However, corruption
reassigns visible outcomes without a hash constraint; 731/3,600, 687/3,600,
and 678/3,600 underlying corrupted tables hash to the held partition. This
means the scrambled control does not have strict table-level held isolation
for its *displayed* (incorrect) evidence. Its original targets remain
training-world targets. These are not guaranteed exact held prompt
duplicates, and the clean arm itself has no such corruption leakage.
The comparison remains a diagnostic of evidence sensitivity, not an airtight
claim of equal held-world exposure. A stronger follow-up should constrain
scrambles to training-table hashes or match table exposure across both arms.
