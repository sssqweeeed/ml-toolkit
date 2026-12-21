"""Evaluate and log an already trained model as an ordinary tracked run."""

import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import cast

import mlflow
from mlflow.models.model import ModelInfo

from .._console import Logger, output_context
from ..config import TrainingConfig
from ..config.training import check_registration_target_logged
from ..data import (
    Pool,
    validate_compatible_pools,
    validate_training_categories,
    validate_training_data,
)
from ..metrics import Metric
from ..models.base import PretrainedModel
from ..reports import DataAnalyzer, ModelEvaluator, PredictionEvaluator
from ..tracking import log_json, nested_run
from .evaluation import log_dataset_params, score_model
from .reporting import (
    log_model_with_baseline,
    prepare_analyzers,
    prepare_evaluators,
    prepare_model_evaluators,
    prepare_psi_baseline,
    print_datasets,
)
from .results import DatasetSplit, TrainingStage
from .workflow import log_run_configuration

logger = Logger(__name__)


@dataclass(frozen=True, kw_only=True)
class TrainingDataInfo:
    """Manually supplied facts about a pretrained model's training data.

    Any field may be unknown; only the given ones are logged.

    Attributes
    ----------
    n_rows : int or None
        Number of training rows; a positive integer.
    date_start, date_end : datetime.date, datetime.datetime or None
        First and last training timestamps, naive. They are logged with
        ``str()`` exactly like the dates of a training pool, so pass
        ``datetime`` values when your pools use a Datetime time column to get
        identical strings. Dates are compared with pool timestamps as
        wall-clock values; a ``date`` means midnight.
    note : str or None
        Free-text provenance, logged as the ``ml_toolkit.train_data_note`` tag.

    Raises
    ------
    ValueError
        If n_rows is not a positive integer (booleans are rejected), a date is
        timezone-aware, the start is after the end, or the note is blank.
    TypeError
        If a date is not a ``date`` or ``datetime``, or the note is not a string.
    """

    n_rows: int | None = None
    date_start: date | None = None
    date_end: date | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if self.n_rows is not None:
            if (
                isinstance(self.n_rows, bool)
                or not isinstance(self.n_rows, numbers.Integral)
                or self.n_rows < 1
            ):
                raise ValueError("n_rows must be a positive integer")
            object.__setattr__(self, "n_rows", int(self.n_rows))
        for name, value in (
            ("date_start", self.date_start),
            ("date_end", self.date_end),
        ):
            if value is not None and not isinstance(value, date):  # pyright: ignore[reportUnnecessaryIsInstance] -- public boundary rejects wrong runtime types
                raise TypeError(f"{name} must be a date or datetime")
        if any(
            isinstance(value, datetime) and value.utcoffset() is not None
            for value in (self.date_start, self.date_end)
        ):
            raise ValueError("date_start and date_end must be naive")
        if (
            self.date_start is not None
            and self.date_end is not None
            and _wall_clock(self.date_start) > _wall_clock(self.date_end)
        ):
            raise ValueError("date_start must not be after date_end")
        if self.note is not None:
            if not isinstance(self.note, str):  # pyright: ignore[reportUnnecessaryIsInstance] -- public boundary rejects wrong runtime types
                raise TypeError("note must be a string")
            if not self.note.strip():
                raise ValueError("note must not be blank")


@dataclass(frozen=True)
class ModelEvaluation:
    """Result of evaluating an already trained model.

    Unlike ``ModelEvaluator`` report hooks, which draw reports for a model
    inside a run, this is the return value of ``evaluate_model`` itself.

    Attributes
    ----------
    features : tuple[str, ...]
        Feature names of the native model.
    train_metrics : dict[str, float] or None
        Metrics on the training pool; None without a train pool.
    test_metrics : dict[str, float] or None
        Metrics on the test pool; None without a test pool.
    model_info : ModelInfo, tuple[ModelInfo, ModelInfo] or None
        MLflow logging result of the model; None when it was not logged.
    """

    features: tuple[str, ...]
    train_metrics: dict[str, float] | None
    test_metrics: dict[str, float] | None
    model_info: ModelInfo | tuple[ModelInfo, ModelInfo] | None


def evaluate_model(
    *,
    model: PretrainedModel,
    metric: Metric,
    run_name: str,
    test: Pool | None = None,
    train: Pool | None = None,
    train_info: TrainingDataInfo | None = None,
    sample: Pool | None = None,
    config: TrainingConfig | None = None,
    prediction_evaluators: PredictionEvaluator
    | list[PredictionEvaluator]
    | None = None,
    data_analyzers: DataAnalyzer | list[DataAnalyzer] | None = None,
    model_evaluators: ModelEvaluator | list[ModelEvaluator] | None = None,
) -> ModelEvaluation:
    """Evaluate and log an already trained model without fitting anything.

    Creates an MLflow run that looks like an ordinary ``train_model`` run, so
    legacy and freshly trained models can be compared in one experiment.

    Parameters
    ----------
    model : PretrainedModel
        Fitted adapter, for example a ``CatBoostRegressionModel`` or a
        ``LightGBMServingModel`` wrapping a loaded Booster.
    metric : Callable
        Receives targets, predictions and weights; returns named scalar scores.
    run_name : str
        Name of the enclosing MLflow run, for example ``"old model"``.
    test : Pool or None, default None
        Held-out rows to score. They must start after the training rows.
    train : Pool or None, default None
        Rows the model was trained on. Scored, logged as train facts and used
        for the PSI baseline. Mutually exclusive with ``train_info``.
    train_info : TrainingDataInfo or None, default None
        Manually known facts about the training data, used when the rows are
        no longer available.
    sample : Pool or None, default None
        Rows for the logged model's input example. Defaults to ``train``, then
        ``test``.
    config : TrainingConfig or None, default None
        Reporting and model packaging settings; None uses ``TrainingConfig()``.
        Tuning and ``fit_on_test`` are not supported.
    prediction_evaluators : PredictionEvaluator, list[PredictionEvaluator], or None, default None
        Prediction reports, as in ``train_model``.
    data_analyzers : DataAnalyzer, list[DataAnalyzer], or None, default None
        Data reports, as in ``train_model``.
    model_evaluators : ModelEvaluator, list[ModelEvaluator], or None, default None
        Reports receiving the model, as in ``train_model``.

    Returns
    -------
    ModelEvaluation
        Native features, train and test metrics when scored, and the model
        logging result when the model was logged.

    Raises
    ------
    ValueError
        If tuning or ``fit_on_test`` is set, both ``train`` and ``train_info``
        are given, a pool is invalid or lacks native model features, training
        rows do not end before the test rows, the registration target is not
        logged, or the model must be logged but no pool supplies an input
        example. All checks run before any MLflow run is created.

    Notes
    -----
    The parent run is tagged ``ml_toolkit.source=pretrained`` and
    ``ml_toolkit.train_data`` with ``pool``, ``manual`` or ``none``, plus
    ``ml_toolkit.train_data_note`` when a note is given. Its configuration
    artifacts and ``configuration/resolved.json`` are logged like in
    ``train_model``; the file holds the native features and a null
    ``validation_split``, without model parameters. One child run is named
    ``test`` when a test pool is given, otherwise ``final_fit``. It holds
    ``train_*`` and ``test_*`` dataset parameters (rows and date range from each
    pool; from ``train_info`` only the known fields), ``train/<metric>`` only
    with a train pool, ``test/<metric>`` with a test pool, report outputs and
    the model when the matching ``log_test_model`` or ``log_final_model`` flag
    is on. Model hyperparameters are stored with the logged model, not as run
    parameters. A PSI baseline needs a train pool, and reports that compare a
    train and a held-out sample are skipped without one.

    Pools are used as given: the PSI baseline packaged with the model and the
    PSI, data-analyzer and permutation reports cover every pool feature. Narrow
    the pools with ``select_features`` to restrict them. Manual dates compare
    with pool timestamps as wall-clock values, a ``date`` meaning midnight. A
    ``train_info`` ending at or after the test start only logs a warning.

    Examples
    --------
    See the documentation's Training guide, "Evaluate an already trained model".
    """
    settings = TrainingConfig() if config is None else config
    with output_context(settings.verbosity):
        features = tuple(model.feature_names)
        stage, log_model = _stage_and_logging(settings, test)
        example = _check_request(
            features,
            test=test,
            train=train,
            train_info=train_info,
            sample=sample,
            config=settings,
            log_model=log_model,
        )
        analyzers = prepare_analyzers(data_analyzers)
        model_reports = prepare_model_evaluators(model_evaluators)
        evaluators = prepare_evaluators(
            prediction_evaluators, settings.reporting, analyzers, model_reports, None
        )
        datasets = {
            split: pool
            for split, pool in ((DatasetSplit.TRAIN, train), (DatasetSplit.TEST, test))
            if pool is not None
        }
        logger.info("Starting evaluation run %s", run_name)
        with nested_run(run_name):
            _tag_run(train=train, train_info=train_info)
            log_run_configuration(settings, evaluators, analyzers, model_reports)
            log_json(
                {"features": list(features), "validation_split": None},
                "configuration/resolved.json",
            )
            if datasets:
                print_datasets(
                    "evaluated data",
                    {part.value: pool for part, pool in datasets.items()},
                )
            with nested_run(stage):
                metrics, model_info = _score_and_log(
                    model,
                    metric,
                    settings,
                    datasets=datasets,
                    train_info=train_info,
                    stage=stage,
                    example=example,
                    evaluators=evaluators,
                    analyzers=analyzers,
                    model_reports=model_reports,
                )
        logger.info("Completed evaluation run %s", run_name)
        return ModelEvaluation(
            features=features,
            train_metrics=metrics.get(DatasetSplit.TRAIN),
            test_metrics=metrics.get(DatasetSplit.TEST),
            model_info=model_info,
        )


def _stage_and_logging(
    config: TrainingConfig, test: Pool | None
) -> tuple[TrainingStage, bool]:
    """Return the child run name and whether the model is logged in it."""
    if test is not None:
        return "test", config.tracking.log_test_model
    return "final_fit", config.tracking.log_final_model


def _score_and_log(
    model: PretrainedModel,
    metric: Metric,
    config: TrainingConfig,
    *,
    datasets: Mapping[DatasetSplit, Pool],
    train_info: TrainingDataInfo | None,
    stage: TrainingStage,
    example: Pool | None,
    evaluators: tuple[PredictionEvaluator, ...],
    analyzers: tuple[DataAnalyzer, ...],
    model_reports: tuple[ModelEvaluator, ...],
) -> tuple[
    dict[DatasetSplit, dict[str, float]], ModelInfo | tuple[ModelInfo, ModelInfo] | None
]:
    """Log train facts, score the pools and package the model in the open child run."""
    if train_info is not None:
        log_dataset_params(
            DatasetSplit.TRAIN,
            n_rows=train_info.n_rows,
            date_start=train_info.date_start,
            date_end=train_info.date_end,
        )
    train = datasets.get(DatasetSplit.TRAIN)
    baseline = (
        None
        if train is None
        else prepare_psi_baseline(
            train, config.reporting, log_model=example is not None, stage=stage
        )
    )
    metrics = (
        score_model(
            model,
            datasets,
            metric,
            config.reporting,
            evaluators,
            analyzers=analyzers,
            model_evaluators=model_reports,
            psi_baseline=baseline,
            stage=stage,
            name=stage,
        ).metrics
        if datasets
        else {}
    )
    model_info = (
        None
        if example is None
        else log_model_with_baseline(model, example, config.tracking, baseline)
    )
    return metrics, model_info


def _wall_clock(value: date) -> datetime:
    """Compare dates and datetimes as wall-clock values: midnight for dates.

    Time zone-aware pool timestamps compare by their local wall clock, the same
    way the naive manual dates are written.
    """
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    return datetime(value.year, value.month, value.day)


def _pool_time_bounds(pool: Pool) -> tuple[datetime, datetime]:
    # Pool validation guarantees a non-null Date or Datetime time column.
    return (
        _wall_clock(cast(date, pool.time.min())),
        _wall_clock(cast(date, pool.time.max())),
    )


def _input_example(
    sample: Pool | None, train: Pool | None, test: Pool | None
) -> Pool | None:
    return next((pool for pool in (sample, train, test) if pool is not None), None)


def _tag_run(*, train: Pool | None, train_info: TrainingDataInfo | None) -> None:
    mlflow.set_tag("ml_toolkit.source", "pretrained")
    mlflow.set_tag(
        "ml_toolkit.train_data",
        "pool" if train is not None else "none" if train_info is None else "manual",
    )
    if train_info is not None and train_info.note is not None:
        mlflow.set_tag("ml_toolkit.train_data_note", train_info.note)


def _check_request(
    features: tuple[str, ...],
    *,
    test: Pool | None,
    train: Pool | None,
    train_info: TrainingDataInfo | None,
    sample: Pool | None,
    config: TrainingConfig,
    log_model: bool,
) -> Pool | None:
    """Reject invalid requests before any MLflow run is created.

    Returns the pool for the model's input example, None when it is not logged.
    """
    if config.tuning is not None:
        raise ValueError("evaluate_model does not tune; set TrainingConfig.tuning=None")
    if config.fit_on_test:
        raise ValueError(
            "evaluate_model does not fit; set TrainingConfig.fit_on_test=False"
        )
    if train is not None and train_info is not None:
        raise ValueError("Pass either train or train_info, not both")
    check_registration_target_logged(
        config.tracking, fit_on_test=False, has_test_sample=test is not None
    )
    for pool in (train, test):
        if pool is not None:
            validate_training_data(pool)
            validate_training_categories(pool)
    for name, pool in (("train", train), ("test", test), ("sample", sample)):
        if pool is not None:
            missing = sorted(set(features) - set(pool.X.columns))
            if missing:
                raise ValueError(f"The {name} pool lacks model features: {missing}")
    if train is not None and test is not None:
        validate_compatible_pools(train, test, context="Train and test pools")
        if _pool_time_bounds(train)[1] >= _pool_time_bounds(test)[0]:
            raise ValueError("Training rows must end before the test sample starts")
    example = _input_example(sample, train, test)
    if log_model and example is None:
        raise ValueError(
            "Logging the model needs rows for its input example: "
            "pass sample, train or test"
        )
    if (
        train_info is not None
        and train_info.date_end is not None
        and test is not None
        and _wall_clock(train_info.date_end) >= _pool_time_bounds(test)[0]
    ):
        logger.warning(
            "train_info.date_end %s is not before the test sample start %s",
            train_info.date_end,
            test.time.min(),
        )
    return example if log_model else None
