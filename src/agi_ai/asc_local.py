"""ASC-12: optimistic local mapping with preselected spatial memories."""
from agi_ai.asc_routing import Router
from agi_ai.asc_world import World


class Navigator:
    def __init__(self, bounds, remembered=None):
        self.bounds = frozenset(bounds)
        self.prior = dict(remembered or {})
        self.seen = {}
        self.world = World()
        self.corrections = 0
        self.invalidations = 0

    def choose(self, pos, goal, neighbors):
        """neighbors maps adjacent in-bounds coordinates to passability."""
        for p, free in {**neighbors, pos: True}.items():
            if p in self.prior and p not in self.seen and self.prior[p] != free:
                self.corrections += 1
            self.seen[p] = free
        self.possible = self.bounds.difference(p for p, free in
                                               (self.prior | self.seen).items() if not free)
        action = self.world.choose(self.possible, pos, goal)
        if action is None and pos != goal and self.prior:
            # Old walls may hide a newly opened route. Keep this visit's evidence.
            self.prior.clear()
            self.invalidations += 1
            return self.choose(pos, goal, neighbors)
        return action

    def observe(self, pos, action, actual):
        self.world.observe(self.possible, pos, action, actual)


class MapBank:
    def __init__(self, bounds, sites, capacity, policy="decay"):
        self.bounds = bounds
        self.maps = {s: {} for s in sites}
        self.router = Router({s: s for s in sites}, capacity, policy) if capacity else None

    def prefetch(self):
        return self.router.select() if self.router else ()

    def start(self, selected, site):
        return Navigator(self.bounds, self.maps[site] if site in selected else {})

    def finish(self, site, nav):
        if self.router:
            if nav.invalidations:
                self.maps[site].clear()
            self.maps[site].update(nav.seen)
            self.router.observe(site)
