# Source dependence and audit reliability

Run `PYTHONPATH=src:. python experiments/source_audits/run.py`.
Five seeds, three depths, two report regimes, 60 episodes per cell.
The same chains and reports are used across policies. Groups have sizes
7, 1 and 1. Group-balanced voting gives each group one vote. The grouped
regime includes both within-group dependence and shared errors across groups.
Audit budgets are 0, 16, 32 and 64 of 128 keys. Audits have 12% error
under either independent errors or a single shared failure per episode.
Each score is [correct, wrong, abstained]. Correct requires terminal
and hop count. The simulator supplies source groups and audit channels.
No neural training or learned source identification is involved.
