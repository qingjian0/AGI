import pytest

from agi_ai import CognitiveSnapshot, EvidenceObservation
from agi_ai.cognition import CognitiveState, Concept, Relation
from agi_ai.cognitive_state import ClaimKey
from agi_ai.world_model import WorldState


def sample_snapshot():
    graph = CognitiveState(
        concepts=(Concept("alice", "Alice"), Concept("paris", "Paris")),
        relations=(Relation("alice", "lives_in", "paris", 0.8),),
    )
    claim = ClaimKey("alice", "lives_in", "paris")
    evidence = (
        EvidenceObservation("e1", claim, "source-a", True, 0.9, 1, "v1"),
        EvidenceObservation("e2", claim, "source-b", False, 0.7, 2, "v3"),
    )
    return CognitiveSnapshot(
        graph=graph,
        world=WorldState(frozenset({"alice_at_home", "paris_exists"})),
        evidence=evidence,
    )


def test_snapshot_composes_graph_world_and_conflicting_evidence():
    state = sample_snapshot()
    claim = ClaimKey("alice", "lives_in", "paris")

    assert state.get_concept("alice") == Concept("alice", "Alice")
    assert state.outgoing("alice", "lives_in") == (
        Relation("alice", "lives_in", "paris", 0.8),
    )
    assert state.world.facts == frozenset({"alice_at_home", "paris_exists"})
    assert tuple(item.supports for item in state.evidence_for(claim)) == (True, False)
    assert len(state.evidence_from_source("source-a")) == 1


def test_append_evidence_returns_a_new_snapshot():
    state = sample_snapshot()
    claim = ClaimKey("alice", "lives_in", "paris")
    next_state = state.append_evidence(
        EvidenceObservation("e3", claim, "source-c", True, 0.6, 3)
    )

    assert len(state.evidence) == 2
    assert len(next_state.evidence) == 3
    assert next_state.evidence[-1].evidence_id == "e3"
    assert next_state.graph is state.graph
    assert next_state.world is state.world


def test_snapshot_rejects_duplicate_evidence_ids():
    state = sample_snapshot()
    with pytest.raises(ValueError, match="unique"):
        CognitiveSnapshot(
            graph=state.graph,
            world=state.world,
            evidence=(state.evidence[0], state.evidence[0]),
        )


def test_snapshot_rejects_dangling_claim_endpoints():
    with pytest.raises(ValueError, match="unknown evidence object"):
        CognitiveSnapshot(
            graph=CognitiveState(concepts=(Concept("alice", "Alice"),)),
            evidence=(
                EvidenceObservation(
                    "e1", ClaimKey("alice", "knows", "missing"), "source-a", True
                ),
            ),
        )


def test_evidence_observation_validates_provenance_and_confidence():
    claim = ClaimKey("alice", "knows", "paris")
    with pytest.raises(ValueError, match="confidence"):
        EvidenceObservation("e1", claim, "source-a", True, 1.2)
    with pytest.raises(ValueError, match="observed_at"):
        EvidenceObservation("e2", claim, "source-a", True, 0.5, -1)
    with pytest.raises(ValueError, match="verification_id"):
        EvidenceObservation("e3", claim, "source-a", True, 0.5, 0, verification_id=" ")


def test_snapshot_freezes_mutable_evidence_input():
    state = sample_snapshot()
    incoming = [state.evidence[0]]
    snapshot = CognitiveSnapshot(graph=state.graph, world=state.world, evidence=incoming)
    incoming.append(state.evidence[1])

    assert len(snapshot.evidence) == 1
    assert isinstance(snapshot.evidence, tuple)


def test_snapshot_rejects_untyped_components():
    with pytest.raises(TypeError, match="graph must be a CognitiveState"):
        CognitiveSnapshot(graph=object())
    with pytest.raises(TypeError, match="world must be a WorldState"):
        CognitiveSnapshot(world=object())


def test_snapshot_action_transition_updates_only_world_component():
    from agi_ai.world_model import ActionSchema

    state = sample_snapshot()
    action = ActionSchema(
        "travel_home_to_paris",
        preconditions=frozenset({"alice_at_home"}),
        add_effects=frozenset({"alice_in_paris"}),
        delete_effects=frozenset({"alice_at_home"}),
    )
    next_state = state.apply_action(action)

    assert "alice_at_home" in state.world.facts
    assert "alice_in_paris" not in state.world.facts
    assert next_state.world.facts == frozenset(
        {"paris_exists", "alice_in_paris"}
    )
    assert next_state.graph is state.graph
    assert next_state.evidence is state.evidence


def test_snapshot_freezes_graph_collections():
    concepts = [Concept("alice", "Alice"), Concept("paris", "Paris")]
    relations = [Relation("alice", "lives_in", "paris", 0.8)]
    original_graph = CognitiveState(concepts=concepts, relations=relations)
    snapshot = CognitiveSnapshot(graph=original_graph)

    concepts.append(Concept("oslo", "Oslo"))
    relations.clear()

    assert tuple(item.concept_id for item in snapshot.concepts) == (
        "alice", "paris"
    )
    assert snapshot.relations == (
        Relation("alice", "lives_in", "paris", 0.8),
    )


def test_snapshot_json_roundtrip_is_canonical():
    state = sample_snapshot()
    encoded = state.to_json()
    restored = CognitiveSnapshot.from_json(encoded)

    assert restored == state
    assert restored.to_json() == encoded
    assert restored.to_dict()["schema_version"] == CognitiveSnapshot.SCHEMA_VERSION


def test_snapshot_parser_rejects_unknown_schema_and_invalid_json():
    with pytest.raises(ValueError, match="schema version"):
        CognitiveSnapshot.from_dict({"schema_version": 999})
    with pytest.raises(ValueError, match="invalid cognitive snapshot JSON"):
        CognitiveSnapshot.from_json("{not-json")
    with pytest.raises(TypeError, match="must be a string"):
        CognitiveSnapshot.from_json(object())
