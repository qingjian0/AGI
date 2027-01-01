"""ASC-10: online macro routing over a persistent archive."""


from agi_ai.asc_extension import learn


class Router:
    def __init__(self, archive, capacity, policy="decay", decay=0.8):
        if not 1 <= capacity <= len(archive) or not 0 <= decay <= 1:
            raise ValueError("invalid capacity or decay")
        if policy not in ("fixed", "lru", "frequency", "decay"):
            raise ValueError("unknown policy")
        self.archive = dict(archive)
        self.capacity = capacity
        self.policy = policy
        self.decay = decay
        self.scores = dict.fromkeys(archive, 0.0)
        self.clock = 0

    def select(self):
        ranked = sorted(self.archive, key=self.scores.get, reverse=True)
        return tuple(sorted(ranked[:self.capacity]))

    def observe(self, expr):
        """Credit the direct macro used by ASC-8, without task or test labels."""
        self.clock += 1
        for key, macro in self.archive.items():
            if self.policy == "decay":
                self.scores[key] *= self.decay
            if expr is None or self.policy == "fixed":
                continue
            if expr == macro or (isinstance(expr, tuple) and expr[1] == macro):
                if self.policy == "lru":
                    self.scores[key] = self.clock
                else:
                    self.scores[key] += 1

    def solve(self, train, answer):
        result = search(self.archive, self.select(), train, answer)
        self.observe(result["expr"])
        return result


def search(archive, active, train, answer):
    """Consult remaining macros before expansion, sharing observations and budget."""
    expr, trace, rows = learn(train, answer, [archive[k] for k in active],
                              reserve=[v for k, v in archive.items() if k not in active])
    return dict(expr=expr, retry=any(stage == "reserve" for stage, _, _ in trace),
                probes=4*len(rows), scanned=sum(row[1] for row in trace))
