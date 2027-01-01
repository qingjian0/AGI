# ASC-6 · one-write context and closed-set recall

From repo root, CPU Python 3.12 standard library:

    PYTHONPATH=src:. python experiments/asc_history/run.py

Regenerates models.json and results.json. Restore a record with History(**record).
ASC-4/5 default radius behavior is inherited through a new pre-write hook.
Only the destination's immediately preceding byte is made available.
This is finite discrete feature selection, without neural training.

For each world query the final digit on chains for both operation types and
90 unequal old/new pairs. Two endpoint checks and four bisection calls per
cell cost 1080 observations. Assume noiseless monotone cutoff below 16.
Equal-value writes and initial assignments fall back to the lower-order
rule when not covered. Compare operation alone, plus new value, plus old
value, or both. Minimize training conflicts then field count; the matched
control excludes old values but receives identical observations.
Field indices: 0 copy flag, 1 new ASCII byte, 2 previous ASCII byte.

ASC-5 replay on seeds 101/103/107 reproduced 285/288 prediction and 168/180
goal success with 120 calls. ASC-6 replay scored 288 and 180. Fresh seeds
211/223/227 reuse the ASC-5 program families, with held names and graphs,
not unseen digit transitions. The same two-step planner scores all arms.

| Environment | Selected fields | Control prediction / goals | Selected prediction / goals |
|---|---|---|---|
| Base | 0 | 288 / 180 | 288 / 180 |
| Digit 9 exception | 0,1 | 288 / 180 | 288 / 180 |
| Only 8 to 9 | 0,1,2 | 282 / 168 | 288 / 180 |

The history model uses 252 actions versus 240 for its control. It retains
all 282 unchanged predictions and 162 non-9 plans. Applied blindly to the
base world it misses 6 predictions and spends 252 actions for 180 goals.

Post-hoc recovery pilot: keep three separately fitted models. At each
supplied episode boundary use only observations to minimize the largest
surviving candidate group. Probe entries are copy, old, new, depth, answer.
Six episodes each score 288/288 and 180/180 after 10 queries total.
The episode order repeats the same three panels; do not pool as independent
evidence. Recall assumes a known model and a reset signal. No autonomous
change-point detection, unseen-world guarantee, or sequential weight updates.
