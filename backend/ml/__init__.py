"""FIRELINE AI — Safe, fail-soft ML inference sidecar package.

Importing this package never eagerly imports scikit-learn or joblib and
never disrupts FireSimulator or MultiAgentCoordinator execution.
"""

from backend.ml.inference import (
    CATEGORICAL_FEATURES,
    EXPECTED_FUEL_CATEGORIES,
    FEATURE_COLUMNS,
    FORBIDDEN_COLUMNS,
    NUMERIC_FEATURES,
    HybridPredictionResult,
    IgnitionProbabilitySidecar,
    MLModelStatus,
)

__all__ = [
    "CATEGORICAL_FEATURES",
    "EXPECTED_FUEL_CATEGORIES",
    "FEATURE_COLUMNS",
    "FORBIDDEN_COLUMNS",
    "NUMERIC_FEATURES",
    "HybridPredictionResult",
    "IgnitionProbabilitySidecar",
    "MLModelStatus",
]
