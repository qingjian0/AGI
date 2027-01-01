import pytest

from agi_ai.source_context import ContextCalibration
from agi_ai.source_stability import ResolvedEvidenceEpisode


def test_context_order_sparse_and_duplicate_guard():
    a = ResolvedEvidenceEpisode(
        "1", ("a", "b"), (True, False), "fam", True, "v1", (("a", "1"), ("b", "2"))
    )
    b = ResolvedEvidenceEpisode(
        "2", ("b", "a"), (False, True), "fam", True, "v2", (("b", "2"), ("a", "1"))
    )
    m = ContextCalibration.fit(("a", "b"), (a, b), minimum=2)
    assert m.posterior((True, False), "fam", (("b", "2"), ("a", "1"))) == 2.5 / 3
    assert m.posterior((True, False), "other", a.source_versions) is None
    assert m.posterior((True, False), "fam", (("a", "1"),)) is None
    assert ContextCalibration.fit(("a", "b"), (a,), minimum=2).models == {}
    with pytest.raises(ValueError, match="repeated"):
        ContextCalibration.fit(("a", "b"), (a, a), minimum=1)
    c = ResolvedEvidenceEpisode(
        "3", a.channel_ids, a.correctness, "fam", True, "v1", a.source_versions
    )
    with pytest.raises(ValueError, match="repeated"):
        ContextCalibration.fit(("a", "b"), (a, c), minimum=1)
