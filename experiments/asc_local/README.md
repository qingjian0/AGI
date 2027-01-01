# ASC-12 — Local mapping and spatial prefetch

Run from the repository root with Python 3.12:

    PYTHONPATH=src:. python -m unittest experiments.asc_local.test_local
    PYTHONPATH=src:. python experiments/asc_local/run.py

Navigator gets grid bounds, position, goal and adjacent passability. Unknown cells are tentatively open in ASC-11 rollouts. Each step updates the observed map and motion hypotheses. A blocked plan discards inherited walls while retaining current evidence. Motion inference restarts from scratch per visit. The environment supplies exact coordinates, cardinal sensors and site identity after prefetch. There is no localization or probabilistic occupancy model.

ASC-10 selects site records before the next request. A miss starts empty and still writes back observations. Capacity limits active reads, not total storage. Cold retains no map across visits. Fixed, LRU and decay prefetch one site. All permits three. Hits count nonempty loaded maps. Revisits count movements into previously visited cells within the episode excluding collisions.

32 paired seeds, each with three recurring 9x9 maps and 24 visits. Each block of eight favors one site with probability .75. Each site repeats its start and goal. Each visit allows 48 actions. Shift changes actuator bindings after five actions every visit and replaces each site's layout from visit four onward with the complement plus a guaranteed route. This deliberately structured change differs from natural map drift. Counts include all actions, including collisions. Results describe these synthetic streams only.

All policies reached all targets. LRU led single-slot policies on action count in both conditions. Compared to cold it saved 1089 stable actions and 449 under shift. Full archive access did better. Corrections count disagreements with loaded maps on first local observation. Invalidations count full prior drops. Binding resets count contradictions in ASC-11.
