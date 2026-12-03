"""System 1 model layer (Spec §4, §10)."""
from system1.models.artifacts import (
    ArtifactManifest,
    discover_artifacts,
    read_manifest,
    verify_artifact,
)
from system1.models.base import ModelUnavailable, System1Model
from system1.models.contracts import (
    DecisionValidationError,
    EntryDecision,
    PositionDecision,
    validate_entry_decision,
    validate_position_decision,
)
from system1.models.inference import InferenceEngine
from system1.models.registry import ModelRegistryService
from system1.models.trader_s1_adapter import TraderS1Adapter
from system1.models.training import (
    Dataset,
    TrainingError,
    TrainingResult,
    build_market_dataset,
    build_trade_dataset,
    train_market_model,
)

__all__ = [
    "ArtifactManifest",
    "Dataset",
    "DecisionValidationError",
    "EntryDecision",
    "InferenceEngine",
    "ModelRegistryService",
    "ModelUnavailable",
    "PositionDecision",
    "System1Model",
    "TraderS1Adapter",
    "TrainingError",
    "TrainingResult",
    "build_market_dataset",
    "build_trade_dataset",
    "discover_artifacts",
    "read_manifest",
    "train_market_model",
    "validate_entry_decision",
    "validate_position_decision",
    "verify_artifact",
]
