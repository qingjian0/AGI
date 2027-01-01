"""ASC-0: recurrent, versioned object memory for fixed-width byte events."""

import numpy as np


class ObjectMemory:
    """Learn how each opcode mixes literal, dereferenced and prior values.

    Each event is (opcode, destination, operand). Values are distributions
    over bytes. Reads precede writes. A snapshot is a copy, not an alias.
    """

    def __init__(self, seed=0):
        self.logits = np.random.default_rng(seed).normal(0, 0.01, (256, 3))

    def forward(self, events, query, *, snapshot=None, trace=False):
        if events.dtype != np.uint8 or events.ndim != 3 or events.shape[2] != 3:
            raise ValueError("expected uint8 [batch, time, 3]")
        batch = len(events)
        if query.shape != (batch,) or query.dtype != np.uint8:
            raise ValueError("expected one byte query per example")
        rows = np.arange(batch)
        shape = (batch, 256, 256)
        if snapshot is not None and snapshot.shape != shape:
            raise ValueError("incompatible memory shape")
        memory = np.zeros(shape) if snapshot is None else snapshot.copy()
        tape = []
        for op, dst, src in events.transpose(1, 2, 0):
            scores = self.logits[op]
            gates = np.exp(scores - scores.max(axis=1, keepdims=True))
            gates /= gates.sum(axis=1, keepdims=True)
            literal = np.zeros((batch, 256))
            literal[rows, src] = 1
            candidates = np.stack((literal, memory[rows, src], memory[rows, dst]), axis=1)
            value = np.einsum("bi,bij->bj", gates, candidates)
            if trace:
                tape.append((op, dst, src, gates, candidates, value))
            memory[rows, dst] = value
        return memory[rows, query], memory, tape

    def update(self, events, query, target, rate):
        """Backpropagate only the final answer loss through overwrite events."""
        output, memory, tape = self.forward(events, query, trace=True)
        rows = np.arange(len(events))
        prob = output[rows, target] + 1e-12
        adjoint = np.zeros_like(memory)
        adjoint[rows, query, target] = -1 / (len(rows) * prob)
        grad = np.zeros_like(self.logits)
        for op, dst, src, gates, candidates, value in reversed(tape):
            incoming = adjoint[rows, dst]
            delta = np.einsum("bj,bij->bi", incoming, candidates - value[:, None])
            np.add.at(grad, op, gates * delta)
            adjoint[rows, dst] = incoming * gates[:, 2:3]
            adjoint[rows, src] += incoming * gates[:, 1:2]
        self.logits -= rate * grad
        return float(-np.log(prob).mean())
