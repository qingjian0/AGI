"""Immutable cross-module snapshot for the symbolic cognition baseline.

The snapshot composes existing concept/relation and world-state structures with
provenance-bearing observations. It deliberately does not infer source
independence or collapse conflicting observations into a probability.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isfinite
from typing import ClassVar

from agi_ai.cognition import CognitiveState, Concept, Relation
from agi_ai.world_model import ActionSchema, WorldState


@dataclass(frozen=True, slots=True)
class ClaimKey:
    """Identity of a directed claim, independent of any confidence estimate."""

    subject_id: str
    relation_type: str
    object_id: str

    def __post_init__(self) -> None:
        if not self.subject_id.strip() or not self.object_id.strip():
            raise ValueError("claim endpoints must not be empty")
        if not self.relation_type.strip():
            raise ValueError("claim relation_type must not be empty")


@dataclass(frozen=True, slots=True)
class EvidenceObservation:
    """One source's observation about a claim.

    confidence describes the strength assigned to this observation, not the
    probability that the claim is true. A verification_id links to an external
    grounding event; it does not itself prove source independence.
    """

    evidence_id: str
    claim: ClaimKey
    source_id: str
    supports: bool
    confidence: float = 1.0
    observed_at: int = 0
    source_version: str | None = None
    verification_id: str | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id.strip() or not self.source_id.strip():
            raise ValueError("evidence_id and source_id must not be empty")
        if type(self.supports) is not bool:
            raise ValueError("supports must be Boolean")
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        if type(self.observed_at) is not int or self.observed_at < 0:
            raise ValueError("observed_at must be a nonnegative integer")
        if self.source_version is not None and not self.source_version.strip():
            raise ValueError("source_version must not be empty when provided")
        if self.verification_id is not None and not self.verification_id.strip():
            raise ValueError("verification_id must not be empty when provided")


@dataclass(frozen=True, slots=True)
class CognitiveSnapshot:
    """Immutable envelope joining graph, world state, and raw source evidence.

    Existing submodules remain usable independently. The envelope provides a
    common serializable boundary for later memory, planning, calibration, and
    learning adapters without imposing a single model or inference rule.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    graph: CognitiveState = field(default_factory=CognitiveState)
    world: WorldState = field(default_factory=WorldState)
    evidence: tuple[EvidenceObservation, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.graph, CognitiveState):
            raise TypeError("graph must be a CognitiveState")
        if not isinstance(self.world, WorldState):
            raise TypeError("world must be a WorldState")
        graph = CognitiveState(
            concepts=tuple(self.graph.concepts),
            relations=tuple(self.graph.relations),
        )
        object.__setattr__(self, "graph", graph)
        evidence = tuple(self.evidence)
        if any(not isinstance(item, EvidenceObservation) for item in evidence):
            raise TypeError("evidence must contain EvidenceObservation values")
        object.__setattr__(self, "evidence", evidence)

        concept_ids = {
            concept.concept_id for concept in self.graph.concepts
        }
        evidence_ids = [item.evidence_id for item in evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence_id values must be unique")
        for item in evidence:
            if item.claim.subject_id not in concept_ids:
                raise ValueError(
                    f"unknown evidence subject: {item.claim.subject_id}"
                )
            if item.claim.object_id not in concept_ids:
                raise ValueError(
                    f"unknown evidence object: {item.claim.object_id}"
                )

    @property
    def concepts(self) -> tuple[Concept, ...]:
        """Expose graph concepts through the shared snapshot interface."""
        return self.graph.concepts

    @property
    def relations(self) -> tuple[Relation, ...]:
        """Expose accepted graph relations through the shared snapshot interface."""
        return self.graph.relations

    def get_concept(self, concept_id: str) -> Concept | None:
        return self.graph.get_concept(concept_id)

    def outgoing(
        self,
        concept_id: str,
        relation_type: str | None = None,
    ) -> tuple[Relation, ...]:
        return self.graph.outgoing(concept_id, relation_type)

    def evidence_for(self, claim: ClaimKey) -> tuple[EvidenceObservation, ...]:
        """Return all matching support and refutation observations in input order."""
        return tuple(item for item in self.evidence if item.claim == claim)

    def evidence_from_source(
        self,
        source_id: str,
    ) -> tuple[EvidenceObservation, ...]:
        """Return all observations attributed to one source identifier."""
        return tuple(item for item in self.evidence if item.source_id == source_id)

    def append_evidence(
        self,
        observation: EvidenceObservation,
    ) -> CognitiveSnapshot:
        """Return a new snapshot with one observation; the old snapshot is unchanged."""
        return CognitiveSnapshot(
            graph=self.graph,
            world=self.world,
            evidence=(*self.evidence, observation),
        )

    def apply_action(self, action: ActionSchema) -> CognitiveSnapshot:
        """Apply one symbolic world action and return a new coherent snapshot."""
        if not isinstance(action, ActionSchema):
            raise TypeError("action must be an ActionSchema")
        return CognitiveSnapshot(
            graph=self.graph,
            world=action.apply(self.world),
            evidence=self.evidence,
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe, versioned representation with stable field order."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "graph": {
                "concepts": [
                    {
                        "concept_id": concept.concept_id,
                        "label": concept.label,
                        "features": list(concept.features),
                    }
                    for concept in self.graph.concepts
                ],
                "relations": [
                    {
                        "source_id": relation.source_id,
                        "relation_type": relation.relation_type,
                        "target_id": relation.target_id,
                        "confidence": relation.confidence,
                    }
                    for relation in self.graph.relations
                ],
            },
            "world": {"facts": sorted(self.world.facts)},
            "evidence": [
                {
                    "evidence_id": item.evidence_id,
                    "claim": {
                        "subject_id": item.claim.subject_id,
                        "relation_type": item.claim.relation_type,
                        "object_id": item.claim.object_id,
                    },
                    "source_id": item.source_id,
                    "supports": item.supports,
                    "confidence": item.confidence,
                    "observed_at": item.observed_at,
                    "source_version": item.source_version,
                    "verification_id": item.verification_id,
                }
                for item in self.evidence
            ],
        }

    def to_json(self) -> str:
        """Serialize canonically for storage, hashing, and reproducible replay."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, payload: object) -> CognitiveSnapshot:
        """Build a validated snapshot from schema-versioned JSON-compatible data."""
        if not isinstance(payload, dict):
            raise TypeError("snapshot payload must be a dictionary")
        if (type(payload.get("schema_version")) is not int
                or payload["schema_version"] != cls.SCHEMA_VERSION):
            raise ValueError("unsupported cognitive snapshot schema version")

        try:
            graph_payload = payload["graph"]
            world_payload = payload["world"]
            if not isinstance(graph_payload, dict) or not isinstance(world_payload, dict):
                raise TypeError("graph and world payloads must be dictionaries")
            concepts = tuple(
                Concept(
                    concept_id=row["concept_id"],
                    label=row["label"],
                    features=row.get("features", ()),
                )
                for row in graph_payload["concepts"]
            )
            relations = tuple(
                Relation(
                    source_id=row["source_id"],
                    relation_type=row["relation_type"],
                    target_id=row["target_id"],
                    confidence=row.get("confidence", 1.0),
                )
                for row in graph_payload["relations"]
            )
            evidence = tuple(
                EvidenceObservation(
                    evidence_id=row["evidence_id"],
                    claim=ClaimKey(
                        subject_id=row["claim"]["subject_id"],
                        relation_type=row["claim"]["relation_type"],
                        object_id=row["claim"]["object_id"],
                    ),
                    source_id=row["source_id"],
                    supports=row["supports"],
                    confidence=row.get("confidence", 1.0),
                    observed_at=row.get("observed_at", 0),
                    source_version=row.get("source_version"),
                    verification_id=row.get("verification_id"),
                )
                for row in payload["evidence"]
            )
            facts = world_payload["facts"]
            if not isinstance(facts, (list, tuple, set, frozenset)):
                raise TypeError("world facts must be a collection of strings")
            return cls(
                graph=CognitiveState(concepts=concepts, relations=relations),
                world=WorldState(frozenset(facts)),
                evidence=evidence,
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"invalid cognitive snapshot payload: {error}") from error

    @classmethod
    def from_json(cls, value: str) -> CognitiveSnapshot:
        """Parse and validate a versioned snapshot JSON document."""
        if not isinstance(value, str):
            raise TypeError("snapshot JSON must be a string")
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("invalid cognitive snapshot JSON") from error
        return cls.from_dict(payload)




__all__ = [
    "ClaimKey",
    "CognitiveSnapshot",
    "EvidenceObservation",
]
