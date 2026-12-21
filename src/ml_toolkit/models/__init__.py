"""Model adapters for training and MLflow inference."""

from .artifacts import TrackingConfig, merge_artifacts
from .base import Model, PretrainedModel, ShrinkableModel
from .catboost_classification import (
    CatBoostClassificationModel,
    CatBoostPUClassificationModel,
)
from .catboost_regression import CatBoostLogLinkRegressionModel, CatBoostRegressionModel
from .inflation_regression import InflationAdjustedModel

__all__ = [
    "Model",
    "TrackingConfig",
    "merge_artifacts",
    "ShrinkableModel",
    "PretrainedModel",
    "CatBoostRegressionModel",
    "CatBoostLogLinkRegressionModel",
    "CatBoostClassificationModel",
    "CatBoostPUClassificationModel",
    "InflationAdjustedModel",
]
