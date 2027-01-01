"""Bounded discrete reference for two relation types and 128 nodes."""


class ChainMemory:
    def __init__(self, votes=1):
        if votes not in (1, 3, 5, 9):
            raise ValueError("unsupported vote count")
        self.data = bytearray([255]) * (256 * votes)
        self.votes = votes

    def write(self, key, value):
        if not (0 <= key < 256 and 0 <= value < 128):
            raise ValueError("invalid observation")
        i = key * self.votes
        end = i + self.votes
        self.data[i : end - 1] = self.data[i + 1 : end]
        self.data[end - 1] = value

    def walk(self, node, kind, minimum=None, *, detect_change=False):
        """Return terminal and hop count, or None on insufficient evidence or cycle."""
        if not (0 <= node < 128 and kind in (0, 1)):
            raise ValueError("invalid query")
        threshold = self.votes // 2 + 1 if minimum is None else minimum
        if not self.votes // 2 < threshold <= self.votes:
            raise ValueError("strict majority required")
        for hops in range(128):
            i = (node + 128 * kind) * self.votes
            window = self.data[i : i + self.votes]
            if (
                detect_change
                and self.votes == 9
                and window[-3:] == window[-1:] * 3
                and window[-1] not in window[:4]
            ):
                window = window[-3:]
                required = 3
            else:
                required = threshold
            nxt = next(
                (v for v in window if v != 255 and window.count(v) >= required), None
            )
            if nxt is None:
                return None
            if nxt == node:
                return node, hops
            node = nxt
        return None
