# ASC-11 — Online actuator inference and replanning

Run `PYTHONPATH=src python experiments/asc_world/run.py` from the repository root with Python 3.12. Standalone CPU experiment, independent of the ASC-10 router.

The agent knows current position, goal, traversable cells, deterministic wall collisions and the family of 24 permutations of four cardinal actions. It learns the binding. Breadth-first search simulates alternative paths under the first surviving hypothesis. When uncertain, choose a move minimizing expected surviving hypotheses under uniform weights, breaking ties in favor of that path. A contradiction restarts filtering from all permutations using the latest observation. Impossible observations raise an error.

256 paired seeds per condition. Each 9x9 map independently blocks cells with probability 0.25 except the start. Resample until a reachable target at least ten steps away exists. The evaluator cuts off after shortest distance plus eight actions. Only the evaluator knows the switch schedule. Stable uses original bindings, changed switches before step one and midway switches after five actions. A change can leave the actions needed along a route unaffected.

Frozen and adaptive get three prior interactions on an open map per seed, excluded from action totals. Frozen never updates. Cold starts uninformed and actively probes. Random also starts uninformed and takes uniform random actions while uncertain. All modes replan. Counts include failed trials. Errors compare the first hypothesis prediction to the actual next position. Optimal counts shortest successful routes. The 3198 stable optimal actions provide the aggregate lower bound in every condition.

Adaptive reached all targets in all three conditions. For changed it used 4057 actions vs 4006 cold, so prior learning did not reduce cost there. Midway it solved 256 vs 229 cold. These controlled tests do not address map learning, noisy actuators or unrestricted dynamics.
