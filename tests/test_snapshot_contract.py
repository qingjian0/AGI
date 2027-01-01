import pytest

from agi_ai.cognition import CognitiveState, Concept
from agi_ai.cognitive_state import CognitiveSnapshot


def test_nested_features_and_graph_collections_are_frozen():
    features = ["initial"]
    concepts = [Concept("a", "A", features)]
    graph = CognitiveState(concepts, [])
    snap = CognitiveSnapshot(graph=graph)
    original = snap.to_json()
    features.append("mutated")
    concepts.append(Concept("b", "B"))
    assert snap.to_json() == original
    assert graph.concepts[0].features == ("initial",)
    assert len(graph.concepts) == 1
    assert hash(snap) == hash(CognitiveSnapshot.from_json(original))


def test_reject_bool_schema_and_string_collections():
    snap = CognitiveSnapshot(graph=CognitiveState((Concept("a", "A"),)))
    p = snap.to_dict()
    p["schema_version"] = True
    with pytest.raises(ValueError, match="schema version"):
        CognitiveSnapshot.from_dict(p)
    p = snap.to_dict()
    p["graph"]["concepts"][0]["features"] = "abc"
    with pytest.raises(ValueError, match="features"):
        CognitiveSnapshot.from_dict(p)
    p = snap.to_dict()
    p["world"]["facts"] = "abc"
    with pytest.raises(ValueError, match="world facts"):
        CognitiveSnapshot.from_dict(p)
