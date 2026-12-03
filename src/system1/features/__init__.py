"""Feature pipeline (Spec §4.2)."""
from system1.features.builder import (
    FeatureBuilder,
    FeatureSchemaMismatch,
    FeatureVector,
    context_from_history,
)
from system1.features.schema import (
    ALL_FEATURES,
    FEATURE_VERSION,
    SCHEMA,
    FeatureSchema,
    FeatureSpec,
    feature_report,
)
from system1.features.validation import FeatureValidationError, validate_feature_vector

__all__ = [
    "ALL_FEATURES",
    "FEATURE_VERSION",
    "SCHEMA",
    "FeatureBuilder",
    "FeatureSchema",
    "FeatureSchemaMismatch",
    "FeatureSpec",
    "FeatureValidationError",
    "FeatureVector",
    "context_from_history",
    "feature_report",
    "validate_feature_vector",
]
