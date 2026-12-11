"""Version-locked weighted ridge regression gradient accumulation and clipping."""

from .contracts import CoerciveModelWeights, GradAccumulatorState, GradStepResult
from .service import CoerciveGradService, default_model_weights, merge_accumulator_states, predict_hcj

__all__ = [
    "CoerciveGradService", "CoerciveModelWeights", "GradAccumulatorState",
    "GradStepResult", "default_model_weights", "merge_accumulator_states", "predict_hcj",
]
