"""Budget-matched replay schedules for the existing Core."""

from collections import Counter


def replay_schedule(target_steps, replay_steps, mode):
    """Return an ordered list of (task, index) into fixed batch ledgers.

    Replay steps count old batches in total; they are drawn equally across
    byte prediction, typed graph, and rule inference.
    """
    if target_steps < 1 or replay_steps < 0 or replay_steps % 3:
        raise ValueError("positive target and nonnegative balanced replay required")
    targets = [("target", i) for i in range(target_steps)]
    old = [(("byte", "graph", "rule")[i % 3], i // 3) for i in range(replay_steps)]
    if mode == "before":
        return old + targets
    if mode == "after":
        return targets + old
    if mode == "interleaved":
        return [
            item
            for i, item in enumerate(targets, 1)
            for item in [
                item,
                *old[(i - 1) * replay_steps // target_steps : i * replay_steps // target_steps],
            ]
        ]
    raise ValueError("unknown schedule")


def exposure(schedule):
    return dict(Counter(task for task, _ in schedule))
