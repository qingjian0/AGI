# ASC-5 · conditional propagation and two-action planning

From repo root, CPU, Python 3.12, standard library:

    PYTHONPATH=src:. python experiments/asc_conditional/run.py

Overwrites candidates.json and results.json. Rehydrate a selected entry with
Conditional(**entry). Keys identify simulator settings for reporting only.
The caller selects the environment. Saved candidates include a known failure.

The learner sees final digit feedback for typed ASC probes. It assumes a
monotone cutoff per (assigned byte, copy flag), probing depth zero and 16
then bisecting four times per cell (120 calls). A cutoff beyond support
declines the model. Trace rows: copy flag, ASCII digit, depth, answer.
Store modal radii and sparse exceptions. The modal ablation drops the
exceptions after seeing the same observations. No learned feature selection,
gradient training, input parsing or automatic skill routing.

Seeds 101,103,107. Reuse ASC-4's held generator, 288 rewired programs per
setting (digits 4–9 only, so digit 3 is absent). Planning probes all digits:
180 episodes per setting, 6 chain lengths 1/3/5/7/9/12, randomized identifiers
and action order. Paired settings reuse panels. Each planner gets the same
three actions: write the root directly, copy to the root, or write the leaf.
Both root and leaf must match the target. Exhaustive shortest-first search
uses the reloaded model alone, at most two actions. Score each selected
sequence independently by backward simulation. Direct writes both goals
in two steps without model queries. Reported steps exclude search and fitting.

| Radii and exception | Modal prediction | Conditional prediction | Modal goals | Conditional goals | Conditional actions |
|---|---:|---:|---:|---:|---:|
| 3/7 |288|288|180|180|240|
| 3/7 digit 3 |288|288|168|180|252|
| 3/7 digit 9 |273|288|168|180|252|
| 8/4 digit 5 |273|288|168|180|252|
| 19/19 |0|0|0|0|0|
| 3/7 only 8 to 9 |285|285|168|168|240|

At 19/19 both learned arms abstained throughout after two calls. Other
misses were errors. The conditional exception switches propagation off when
the old value is 8 and the new one 9. Calibration observes 0 to 9 and
misses it. Direct control reached 180/180 with 360 actions everywhere,
including both failure panels. Added after inspecting first results.
This is a controlled pilot, not a general planning or cost advantage.
