"""Model adapter system. See docs/MODEL_ADAPTERS.md for how to add a new architecture."""
from visionlab.models.base import (  # noqa: F401
    Capability,
    DetectorAdapter,
    Detections,
    ModelInfo,
    TrainControl,
    TrainOutcome,
    TrainReporter,
    TrainRequest,
    VariantInfo,
)
