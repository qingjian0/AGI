import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
from experiments.sequence_continual.run import STEPS, schedule_index


def test_matched_exposure():
    def indices(mode):
        return [i for j in range(STEPS) for i in range(*schedule_index(j, mode).indices(2*STEPS))]
    assert indices("frontloaded") == indices("mixed") == list(range(2*STEPS))
    assert indices("correction_only") == []
    with pytest.raises(ValueError):
        schedule_index(STEPS,"mixed")
