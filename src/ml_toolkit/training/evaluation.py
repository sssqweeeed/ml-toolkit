"""Predict and score train, validation and test datasets."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import cast

import mlflow
import numpy as np
import polars as pl

from .._console import Logger, metrics
from ..config import ReportingConfig
from ..data import Pool, concat_pools
from ..metrics import Metric, calculate_metrics
from ..models.base import Model, PretrainedModel
from ..psi import PSIBaseline
from ..reports import DataAnalyzer, ModelEvaluator, PredictionEvaluator
from ..types import FloatArray
from .reporting import evaluate_report_metrics, report_predictions
from .results import DatasetSplit, TrainingStage

logger = Logger(__name__)


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[DatasetSplit, dict[str, float]]
    objective_metrics: dict[str, float] | None = None


def log_dataset_params(
    split: DatasetSplit,
    *,
    n_rows: int | None,
    date_start: date | None,
    date_end: date | None,
) -> None:
    """Log the known facts about one dataset as MLflow parameters."""
    values: dict[str, int | str] = {}
    if n_rows is not None:
        values[f"{split.value}_n_rows"] = n_rows
    if date_start is not None:
        values[f"{split.value}_date_start"] = str(date_start)
    if date_end is not None:
        values[f"{split.value}_date_end"] = str(date_end)
    mlflow.log_params(values)


def score_model(
    model: Model | PretrainedModel,
    datasets: Mapping[DatasetSplit, Pool],
    metric: Metric,
    reporting: ReportingConfig,
    evaluators: tuple[PredictionEvaluator, ...],
    *,
    analyzers: tuple[DataAnalyzer, ...] = (),
    model_evaluators: tuple[ModelEvaluator, ...] = (),
    stage: TrainingStage,
    name: str,
    psi_baseline: PSIBaseline | None = None,
    objective_evaluator: PredictionEvaluator | None = None,
) -> EvaluationResult:
    """Score one or two datasets in insertion order.

    The datasets are an optional train pool first, then at most one held-out
    pool; one or two pools in total.
    """
    if not 1 <= len(datasets) <= 2:
        raise ValueError("score_model needs one or two datasets")
    scores: dict[DatasetSplit, dict[str, float]] = {}
    predictions: dict[DatasetSplit, FloatArray] = {}
    for dataset_split, data in datasets.items():
        prediction = model.predict_pool(data)
        predictions[dataset_split] = prediction
        scores[dataset_split] = calculate_metrics(metric, data, prediction)
        log_dataset_params(
            dataset_split,
            n_rows=len(data),
            # Pool validation guarantees a non-null Date or Datetime time column.
            date_start=cast(date, data.time.min()),
            date_end=cast(date, data.time.max()),
        )
        mlflow.log_metrics(
            {
                f"{dataset_split.value}/{key}": value
                for key, value in scores[dataset_split].items()
            }
        )
        logger.debug(
            "Evaluation %s %s metrics: %s",
            name,
            dataset_split.value,
            scores[dataset_split],
            console=stage == "tuning",
        )
    if stage != "tuning":
        metrics(
            f"{name} metrics",
            {part.value: values for part, values in scores.items()},
        )
    enabled = {
        "tuning": reporting.on_tuning,
        "validation": reporting.on_validation,
        "test": reporting.on_test,
        "final_fit": reporting.on_final_fit,
    }[stage]
    reports_enabled = enabled and bool(
        evaluators
        or model_evaluators
        or analyzers
        or reporting.psi
        or reporting.shap is not None
    )
    objective_metrics = None
    if reports_enabled or objective_evaluator is not None:
        pools = list(datasets.values())
        data = concat_pools(pools[0], pools[1] if len(pools) > 1 else None)
        prediction = (
            np.concatenate(list(predictions.values()))
            if len(pools) > 1
            else predictions[next(iter(datasets))]
        )
        labels = pl.concat(
            [
                pl.repeat(part.value, len(pool), dtype=pl.String, eager=True)
                for part, pool in datasets.items()
            ]
        ).rename("split")
        if objective_evaluator is not None:
            objective_metrics = evaluate_report_metrics(
                name=objective_evaluator.name,
                evaluate=lambda: objective_evaluator.evaluate(
                    data=data, prediction=prediction, split=labels
                ),
                context=f"Prediction evaluation evaluator={objective_evaluator.name}, stage={name}",
            )
        if reports_enabled:
            report_predictions(
                model=model,
                data=data,
                prediction=prediction,
                split=labels,
                evaluators=evaluators,
                model_evaluators=model_evaluators,
                metric=metric,
                analyzers=analyzers,
                config=reporting,
                stage=name,
                psi_baseline=psi_baseline,
                scored_evaluator=objective_evaluator,
            )
    return EvaluationResult(scores, objective_metrics)
