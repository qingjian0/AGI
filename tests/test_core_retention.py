from collections import Counter

import pytest

from agi_ai.core_retention import exposure, replay_schedule


def test_replay_budget_and_order():
    baseline = replay_schedule(84, 36, "before")
    for mode in ("after", "interleaved"):
        schedule = replay_schedule(84, 36, mode)
        assert Counter(schedule) == Counter(baseline)
        assert exposure(schedule) == {"byte": 12, "graph": 12, "rule": 12, "target": 84}
        assert [index for task, index in schedule if task == "target"] == list(range(84))
    assert replay_schedule(84, 0, "interleaved") == [("target", i) for i in range(84)]


def test_invalid_replay():
    for config in ((0, 3, "after"), (1, 4, "before"), (1, -3, "after"), (1, 3, "bad")):
        with pytest.raises(ValueError):
            replay_schedule(*config)
