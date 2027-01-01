"""AGI-AI research foundation.

The package starts with inspectable, testable research primitives.
It does not claim to implement artificial general intelligence.
"""

from agi_ai.cognition import CognitiveState, Concept, Relation
from agi_ai.cognitive_state import ClaimKey, CognitiveSnapshot, EvidenceObservation
from agi_ai.composition import find_relation_paths
from agi_ai.evidence_calibration import EvidenceCalibration
from agi_ai.numeric_cognition import Candidate as NumericCandidate
from agi_ai.numeric_cognition import Evidence as NumericEvidence
from agi_ai.numeric_cognition import Mapping as NumericMapping
from agi_ai.numeric_cognition import Observation as NumericObservation
from agi_ai.numeric_cognition import Query as NumericQuery
from agi_ai.numeric_cognition import (
    agreement_probe,
    disagreement_query,
    learn_candidates,
    select_mapping,
)
from agi_ai.source_stability import (
    AnchorOutcome,
    DelayedAnchorDriftMonitor,
    DependencyEdge,
    DriftDecision,
    PairwiseDependencyModel,
    ResolvedEvidenceEpisode,
    select_mapping_with_dependency_guard,
)
from agi_ai.world_model import ActionSchema, WorldState, find_plan, simulate

__version__ = "0.3.0"

__all__ = [
    "ActionSchema",
    "AnchorOutcome",
    "ClaimKey",
    "CognitiveSnapshot",
    "CognitiveState",
    "Concept",
    "DelayedAnchorDriftMonitor",
    "DependencyEdge",
    "DriftDecision",
    "EvidenceCalibration",
    "EvidenceObservation",
    "NumericCandidate",
    "NumericEvidence",
    "NumericMapping",
    "NumericObservation",
    "NumericQuery",
    "PairwiseDependencyModel",
    "Relation",
    "ResolvedEvidenceEpisode",
    "WorldState",
    "__version__",
    "agreement_probe",
    "disagreement_query",
    "find_plan",
    "find_relation_paths",
    "learn_candidates",
    "select_mapping",
    "select_mapping_with_dependency_guard",
    "simulate",
]
