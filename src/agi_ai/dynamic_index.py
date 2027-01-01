"""Optional exact mutable discrete pointer index.

Memoized powers record their dependencies. An overwrite invalidates only
cached powers depending on the changed edge. Fixed-hop cycles are valid;
terminal walks explicitly distinguish cycles, missing edges, and horizon.
"""
from collections import defaultdict

import numpy as np


class _CacheLimit(Exception):
    pass


class DynamicIndex:
    def __init__(self, edge, *, max_cached=None):
        edge = np.asarray(edge)
        if edge.ndim != 1 or edge.dtype.kind not in "iu" or np.any(edge < -1):
            raise ValueError("expected compact integer edge table")
        if np.any(edge >= len(edge)):
            raise ValueError("edge outside compact domain")
        self.edge = edge.astype(np.int64, copy=True)
        self.cache = {}
        self.parents = defaultdict(set)
        self.dependencies = {}
        self.invalidated = 0
        if max_cached is not None and (type(max_cached) is not int or max_cached < 1):
            raise ValueError("positive cache budget required")
        self.max_cached = max_cached
        self.cache_disabled = False
        self.fallbacks = 0

    def _check(self, node):
        if not isinstance(node, (int, np.integer)) or not 0 <= node < len(self.edge):
            raise ValueError("node outside compact domain")
        return int(node)

    def write(self, node, value):
        node = self._check(node)
        if value != -1:
            value = self._check(value)
        elif not isinstance(value, (int, np.integer)):
            raise ValueError("integer edge required")
        if self.edge[node] == value:
            return
        self.edge[node] = value
        # Parent edges are traversed before removing reverse dependencies.
        queue = [(node, 0)]
        while queue:
            key = queue.pop()
            queue.extend(self.parents.pop(key, ()))
            if key in self.cache:
                self.invalidated += 1
                del self.cache[key]
                for dependency in self.dependencies.pop(key):
                    users = self.parents.get(dependency)
                    if users is not None:
                        users.discard(key)
                        if not users:
                            del self.parents[dependency]

    def _jump(self, node, level):
        if node < 0:
            return -1
        if level == 0:
            return int(self.edge[node])
        key = node, level
        if key in self.cache:
            return self.cache[key]
        first = node, level - 1
        middle = self._jump(*first)
        deps = {first}
        if middle >= 0:
            second = middle, level - 1
            dest = self._jump(*second)
            deps.add(second)
        else:
            dest = -1
        if self.max_cached is not None and len(self.cache) >= self.max_cached:
            raise _CacheLimit
        self.cache[key] = dest
        self.dependencies[key] = deps
        for dep in deps:
            self.parents[dep].add(key)
        return dest

    def _endpoint(self, node, hops):
        node = self._check(node)
        if not isinstance(hops, (int, np.integer)) or not 0 <= hops <= 2**63 - 1:
            raise ValueError("invalid hop count")
        level = 0
        while hops and node >= 0:
            if hops & 1:
                node = self._jump(node, level)
            hops >>= 1
            level += 1
        return node

    def endpoint(self, node, hops):
        return int(self.endpoint_batch([node], hops)[0])

    def endpoint_batch(self, nodes, hops):
        nodes = np.asarray(nodes)
        if (nodes.ndim != 1 or nodes.dtype.kind not in "iu" or np.any(nodes < 0)
                or np.any(nodes >= len(self.edge))):
            raise ValueError("invalid query batch")
        if not isinstance(hops, (int, np.integer)) or not 0 <= hops <= 2**63 - 1:
            raise ValueError("invalid hop count")
        if not self.cache_disabled:
            try:
                return np.array([self._endpoint(node, hops) for node in nodes],
                                dtype=np.int64)
            except _CacheLimit:
                self.cache.clear()
                self.dependencies.clear()
                self.parents.clear()
                self.cache_disabled = True
                self.fallbacks += 1
        # Permanently fall back to exact direct vector gathers after hitting
        # the configured cache-entry cap. No unbounded dependency growth.
        sentinel = len(self.edge)
        edge = np.r_[np.where(self.edge < 0, sentinel, self.edge), sentinel]
        pos = nodes.astype(np.int64, copy=True)
        for _ in range(hops):
            pos = edge[pos]
        return np.where(pos == sentinel, -1, pos)

    def walk(self, node, limit):
        """Self edge terminates before traversing it, non-self cycles abstain."""
        node = self._check(node)
        if not isinstance(limit, (int, np.integer)) or limit < 0:
            raise ValueError("invalid horizon")
        seen = set()
        for hops in range(limit + 1):
            if node in seen:
                return None, hops, "cycle"
            seen.add(node)
            nxt = int(self.edge[node])
            if nxt < 0:
                return None, hops, "missing"
            if nxt == node:
                return node, hops, "terminal"
            if hops == limit:
                return None, hops, "horizon"
            node = nxt
        raise AssertionError("unreachable")
