# ASC-17 — Interruptible action chunks

Run with Python 3.12 from the repository root:

    PYTHONPATH=src:. python -m unittest experiments.asc_skills.test_skills experiments.asc_temporal.test_temporal
    PYTHONPATH=src:. python experiments/asc_skills/run.py

Controlled ASC-11/12 grid experiment. Exact position, goal, bounds, cardinal controls and noiseless adjacent passability are supplied. This isolates skill reuse from ASC-16 localization. Unseen cells are optimistically traversable. Every action checks the remaining segment for new obstacles, goal changes and unexpected positions.

Mine 2–6 action sequences from successful one-step planner traces on seeds 256–383. Rank by distinct trace count × (length − 1), require three traces, retain 16. The controller takes the longest matching route prefix and uses its endpoint as a waypoint. Random chunks match the length distribution. Fixed six and full route caching are stronger controls.

Seeds 384–639 compare planning calls. Learned prefixes save calls vs single steps but lose to simple caching. After this comparison we added hybrid execution. A learned sequence can bypass search if it reaches the goal at Manhattan distance without hitting a known wall. Otherwise cache the full optimistic route. Seeds 640–895 evaluate that change separately. Both cache and hybrid solve 256/256 in 4063 actions, with 1004 vs 978 breadth-first searches. There are 27 direct selections, including interrupted attempts. Counts exclude lookup, validation and mining costs. No runtime speedup is established. Waypoints are derived from segments. No independent discovery of semantic goals is claimed.
