"""ASC-1: supervised byte transducer and sparse execution of frozen ASC-0 gates."""

from collections import Counter, defaultdict

import numpy as np


def fit_reader(traces):
    """Each training trace provides one action per byte. Reject ambiguous cells."""
    cells = defaultdict(Counter)
    for trace in traces:
        state = "start"
        for byte, action in trace:
            cells[state, byte][action] += 1
            if action != "skip":
                state = action
    return {f"{s}/{b}": next(iter(counts)) for (s, b), counts in cells.items()
            if len(counts) == 1}


def read_events(data, reader, *, first_only=False):
    """Bind full identifier spans by exact equality. None means abstain."""
    fields = {key: bytearray() for key in ("dst", "src", "literal", "query")}
    events = []
    state = "start"
    for byte in data:
        action = reader.get(f"{state}/{byte}")
        if action is None:
            return None
        if action == "skip":
            continue
        state = action
        if action in fields:
            if not first_only or not fields[action]:
                fields[action].append(byte)
        elif action == "commit":
            dst, src, lit = (bytes(fields[k]) for k in ("dst", "src", "literal"))
            if not dst or bool(src) == bool(lit) or len(lit) > 1:
                return None
            events.append((252 if src else 251, dst, src or lit))
            for field in fields.values():
                field.clear()
    if state != "query":
        return None
    return events, bytes(fields["query"])


def predict(data, reader, logits, *, first_only=False, live_links=False):
    """Harden the three learned write choices. Live links are an ablation."""
    decoded = read_events(data, reader, first_only=first_only)
    if decoded is None:
        return None
    events, query = decoded
    writes = np.argmax(logits, axis=1)
    memory = {}
    for op, dst, arg in events:
        choice = writes[op - 251]
        if choice == 0:
            memory[dst] = arg[0]
        elif choice == 1:
            if arg not in memory:
                return None
            memory[dst] = arg if live_links else memory[arg]
    value = memory.get(query)
    visited = set()
    while isinstance(value, bytes):
        if value in visited:
            return None
        visited.add(value)
        value = memory.get(value)
    return value
