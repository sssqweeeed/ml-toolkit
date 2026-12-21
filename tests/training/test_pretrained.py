"""Pretrained models are evaluated and logged without refitting."""

import json
import logging
import re
from datetime import date, datetime, timedelta, timezone

import mlflow
import numpy as np
import polars as pl
import pytest

from examples.project_pool import ProjectPool
from ml_toolkit.inflation import ConstantRateInflation
from ml_toolkit.config import ReportingConfig, TrainingConfig, TuningConfig
from ml_toolkit.metrics import calculate_metrics
from ml_toolkit.models import (
    CatBoostRegressionModel,
    InflationAdjustedModel,
    TrackingConfig,
)
from ml_toolkit.psi import load_psi_baseline
from ml_toolkit.reports import ShrinkCurve
from ml_toolkit.training import (
    Holdout,
    ModelEvaluation,
    TrainingDataInfo,
    evaluate_model,
    train_model,
)
from tests.models.support import PARAMS
from tests.support.training import list_all_artifacts, mae, setup_mlflow


def make_pool(start=0, stop=24, *, as_datetime=False):
    rows = np.arange(start, stop)
    origin = datetime(2024, 1, 1) if as_datetime else date(2024, 1, 1)
    return ProjectPool(
        pl.DataFrame(
            {
                "x": rows.astype(float),
                "z": (rows % 5).astype(float),
            }
        ),
        pl.Series("target", rows.astype(float) + 1),
        pl.Series("date", [origin + timedelta(days=30 * int(n)) for n in rows]),
        pl.Series("weight", np.ones(len(rows))),
        numerical_features=("x", "z"),
    )


@pytest.fixture
def pools():
    full = make_pool()
    return full.take(range(16)), full.take(range(16, 24))


@pytest.fixture
def fitted(pools):
    return CatBoostRegressionModel(PARAMS).fit(pools[0])


@pytest.fixture
def tracked(tmp_path):
    setup_mlflow(tmp_path)
    return tmp_path


def runs_by_name():
    return {
        run.data.tags["mlflow.runName"]: run
        for run in mlflow.search_runs(output_format="list")
    }


def quiet(**kwargs):
    return TrainingConfig(verbosity="silent", **kwargs)


def test_train_and_test_pools_log_an_ordinary_run(tracked, pools, fitted):
    train, test = pools
    result = evaluate_model(
        model=fitted,
        metric=mae,
        run_name="old model",
        test=test,
        train=train,
        config=quiet(),
    )
    assert isinstance(result, ModelEvaluation)
    assert result.features == ("x", "z")
    runs = runs_by_name()
    parent, child = runs["old model"], runs["test"]
    assert parent.data.tags["ml_toolkit.source"] == "pretrained"
    assert parent.data.tags["ml_toolkit.train_data"] == "pool"
    assert "ml_toolkit.train_data_note" not in parent.data.tags
    assert child.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert child.data.params["train_n_rows"] == str(len(train))
    assert child.data.params["train_date_start"] == str(train.time.min())
    assert child.data.params["train_date_end"] == str(train.time.max())
    assert child.data.params["test_n_rows"] == str(len(test))
    for split, pool in (("train", train), ("test", test)):
        expected = calculate_metrics(mae, pool, fitted.predict_pool(pool))
        reported = result.train_metrics if split == "train" else result.test_metrics
        assert reported
        for key, value in expected.items():
            assert child.data.metrics[f"{split}/{key}"] == pytest.approx(value)
    assert result.train_metrics == {
        k: pytest.approx(v)
        for k, v in calculate_metrics(mae, train, fitted.predict_pool(train)).items()
    }
    client = mlflow.MlflowClient()
    path = client.download_artifacts(parent.info.run_id, "configuration/resolved.json")
    with open(path, encoding="utf-8") as handle:
        resolved = json.load(handle)
    assert resolved == {"features": ["x", "z"], "validation_split": None}
    assert result.model_info is not None
    assert not any(key in child.data.params for key in ("iterations", "depth"))
    logged = mlflow.get_logged_model(result.model_info.model_id)
    assert logged.params["iterations"] == "5"
    loaded = mlflow.pyfunc.load_model(f"runs:/{child.info.run_id}/model")
    np.testing.assert_allclose(
        np.asarray(loaded.predict(test.to_model_input())),
        fitted.predict_pool(test),
    )


def test_run_has_the_same_keys_as_a_training_run(tracked, pools, fitted):
    train, test = pools
    evaluate_model(
        model=fitted,
        metric=mae,
        run_name="old",
        test=test,
        train=train,
        config=quiet(),
    )
    train_model(
        splitter=Holdout(make_pool(), val_size=4, test_size=8),
        params=PARAMS,
        model_factory=CatBoostRegressionModel,
        metric=mae,
        run_name="new",
        config=quiet(),
    )
    tests = [
        run
        for run in mlflow.search_runs(output_format="list")
        if run.data.tags["mlflow.runName"] == "test"
    ]
    assert len(tests) == 2
    old, new = (
        tests
        if tests[0].data.tags["mlflow.parentRunId"] == runs_by_name()["old"].info.run_id
        else tests[::-1]
    )

    def keys(run):
        return {
            key for key in run.data.params if key.startswith(("train_", "test_"))
        }, set(run.data.metrics)

    assert keys(old) == keys(new)
    client = mlflow.MlflowClient()
    assert sorted(list_all_artifacts(client, old.info.run_id)) == sorted(
        list_all_artifacts(client, new.info.run_id)
    )


def test_manual_info_logs_only_known_facts(tracked, pools, fitted):
    _, test = pools
    info = TrainingDataInfo(
        date_start=date(2022, 1, 1), date_end=date(2023, 12, 31), note="legacy v1"
    )
    result = evaluate_model(
        model=fitted,
        metric=mae,
        run_name="old",
        test=test,
        train_info=info,
        config=quiet(),
    )
    runs = runs_by_name()
    params, tags = runs["test"].data.params, runs["old"].data.tags
    assert params["train_date_start"] == "2022-01-01"
    assert params["train_date_end"] == "2023-12-31"
    assert "train_n_rows" not in params
    assert not any(key.startswith("train/") for key in runs["test"].data.metrics)
    assert tags["ml_toolkit.train_data"] == "manual"
    assert tags["ml_toolkit.train_data_note"] == "legacy v1"
    assert result.train_metrics is None and result.test_metrics is not None


def child_of(parent_name):
    parent = runs_by_name()[parent_name]
    (child,) = mlflow.search_runs(
        filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
        output_format="list",
    )
    return child


@pytest.mark.parametrize("as_datetime", [False, True])
def test_manual_dates_log_the_same_strings_as_pool_dates(tracked, as_datetime):
    full = make_pool(as_datetime=as_datetime)
    train, test = full.take(range(16)), full.take(range(16, 24))
    model = CatBoostRegressionModel(PARAMS).fit(train)
    evaluate_model(
        model=model,
        metric=mae,
        run_name="pool",
        train=train,
        test=test,
        config=quiet(),
    )
    info = TrainingDataInfo(date_start=train.time.min(), date_end=train.time.max())
    evaluate_model(
        model=model,
        metric=mae,
        run_name="manual",
        train_info=info,
        test=test,
        config=quiet(),
    )
    from_pool = child_of("pool").data.params
    manual = child_of("manual").data.params
    for key in ("train_date_start", "train_date_end"):
        assert manual[key] == from_pool[key]
    assert isinstance(train.time.min(), datetime) is as_datetime


def test_no_info_logs_no_train_facts(tracked, pools, fitted):
    _, test = pools
    evaluate_model(model=fitted, metric=mae, run_name="old", test=test, config=quiet())
    runs = runs_by_name()
    assert runs["old"].data.tags["ml_toolkit.train_data"] == "none"
    assert not any(key.startswith("train_") for key in runs["test"].data.params)


def test_sample_only_logs_the_model_without_metrics(tracked, pools, fitted):
    train, _ = pools
    result = evaluate_model(
        model=fitted, metric=mae, run_name="old", sample=train, config=quiet()
    )
    child = runs_by_name()["final_fit"]
    assert result.model_info is not None
    assert result.train_metrics is None and result.test_metrics is None
    assert not child.data.metrics
    assert "test" not in runs_by_name()


def test_not_logging_needs_no_rows(tracked, fitted):
    config = quiet(tracking=TrackingConfig(log_final_model=False))
    result = evaluate_model(model=fitted, metric=mae, run_name="old", config=config)
    assert result.model_info is None
    assert "model" not in {
        item.path
        for item in mlflow.MlflowClient().list_artifacts(
            runs_by_name()["final_fit"].info.run_id
        )
    }


def failing(**kwargs):
    kwargs.setdefault("metric", mae)
    kwargs.setdefault("run_name", "old")
    kwargs.setdefault("config", quiet())
    return lambda model: evaluate_model(model=model, **kwargs)


def test_boundary_errors_create_no_run(tracked, pools, fitted):
    train, test = pools
    cases = [
        (
            "either train or train_info",
            dict(train=train, train_info=TrainingDataInfo(n_rows=3)),
        ),
        (
            "does not tune",
            dict(
                test=test,
                config=quiet(tuning=TuningConfig(metric="mae", direction="minimize")),
            ),
        ),
        ("fit_on_test", dict(test=test, config=quiet(fit_on_test=True))),
        ("lacks model features: ['z']", dict(test=test.select_features(("x",)))),
        ("must end before", dict(train=test, test=train)),
        ("needs rows for its input example", dict()),
        (
            "registered_model_name",
            dict(
                test=test,
                config=quiet(
                    tracking=TrackingConfig(
                        registered_model_name="m", log_test_model=False
                    )
                ),
            ),
        ),
    ]
    for message, kwargs in cases:
        with pytest.raises(ValueError, match=re.escape(message)):
            failing(**kwargs)(fitted)
        assert mlflow.search_runs(output_format="list") == []


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"n_rows": 0}, "positive"),
        ({"n_rows": -1}, "positive"),
        ({"n_rows": True}, "positive"),
        ({"date_start": date(2024, 2, 1), "date_end": date(2024, 1, 1)}, "after"),
        ({"note": "  "}, "blank"),
    ],
)
def test_invalid_training_data_info(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TrainingDataInfo(**kwargs)


def test_mixed_date_and_datetime_bounds_compare():
    TrainingDataInfo(date_start=date(2024, 1, 1), date_end=datetime(2024, 1, 1))
    with pytest.raises(ValueError, match="after"):
        TrainingDataInfo(date_start=datetime(2024, 1, 2), date_end=date(2024, 1, 1))


@pytest.mark.parametrize(
    "kwargs,error,message",
    [
        ({"date_start": "2024-01-01"}, TypeError, "date_start must be a date"),
        ({"date_end": "2024-01-01"}, TypeError, "date_end must be a date"),
        ({"note": 5}, TypeError, "note must be a string"),
        ({"n_rows": "3"}, ValueError, "positive integer"),
        (
            {"date_start": datetime(2024, 1, 1, tzinfo=timezone.utc)},
            ValueError,
            "must be naive",
        ),
        (
            {"date_end": datetime(2024, 1, 1, tzinfo=timezone.utc)},
            ValueError,
            "must be naive",
        ),
    ],
)
def test_training_data_info_rejects_wrong_types(kwargs, error, message):
    with pytest.raises(error, match=message):
        TrainingDataInfo(**kwargs)


def test_numpy_integers_are_stored_as_int():
    info = TrainingDataInfo(n_rows=np.int64(7))
    assert info.n_rows == 7 and type(info.n_rows) is int


@pytest.mark.parametrize("offset,warns", [(-1, False), (0, True), (1, True)])
def test_warning_when_training_window_reaches_the_test_sample(
    tracked, pools, fitted, caplog, offset, warns
):
    _, test = pools
    caplog.set_level(logging.WARNING, logger="ml_toolkit")
    info = TrainingDataInfo(date_end=test.time.min() + timedelta(days=offset))
    evaluate_model(
        model=fitted,
        metric=mae,
        run_name="old",
        test=test,
        train_info=info,
        config=quiet(),
    )
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and record.name.startswith("ml_toolkit")
    ]
    expected = (
        f"train_info.date_end {info.date_end} is not before the test sample start "
        f"{test.time.min()}"
    )
    assert (expected in messages) is warns


def test_note_alone_logs_no_train_facts(tracked, pools, fitted):
    _, test = pools
    evaluate_model(
        model=fitted,
        metric=mae,
        run_name="old",
        test=test,
        train_info=TrainingDataInfo(note="x"),
        config=quiet(),
    )
    runs = runs_by_name()
    assert runs["old"].data.tags["ml_toolkit.train_data"] == "manual"
    assert runs["old"].data.tags["ml_toolkit.train_data_note"] == "x"
    assert not any(key.startswith("train_") for key in runs["test"].data.params)


def test_train_only_run_uses_the_final_fit_stage(tracked, pools, fitted):
    train, _ = pools
    result = evaluate_model(
        model=fitted, metric=mae, run_name="old", train=train, config=quiet()
    )
    runs = runs_by_name()
    assert "test" not in runs
    metrics = runs["final_fit"].data.metrics
    assert any(key.startswith("train/") for key in metrics)
    assert not any(key.startswith("test/") for key in metrics)
    assert result.train_metrics and result.test_metrics is None
    assert result.model_info is not None


def test_inflation_adjusted_model(tracked, pools):
    train, test = pools
    adjusted = InflationAdjustedModel(
        CatBoostRegressionModel(PARAMS), ConstantRateInflation(0.03), date(2024, 1, 1)
    ).fit(train)
    result = evaluate_model(
        model=adjusted,
        metric=mae,
        run_name="old",
        test=test,
        train=train,
        config=quiet(),
    )
    assert result.features == ("x", "z")
    assert result.test_metrics is not None
    expected = calculate_metrics(mae, test, adjusted.predict_pool(test))
    child = runs_by_name()["test"]
    for key, value in expected.items():
        assert child.data.metrics[f"test/{key}"] == pytest.approx(value)
    assert result.model_info is not None


def test_registered_model_name_registers_the_logged_model(tracked, pools, fitted):
    train, test = pools
    evaluate_model(
        model=fitted,
        metric=mae,
        run_name="old",
        test=test,
        train=train,
        config=quiet(tracking=TrackingConfig(registered_model_name="legacy")),
    )
    versions = mlflow.MlflowClient().search_model_versions("name='legacy'")
    assert len(versions) == 1


def test_psi_baseline_is_packaged_only_with_a_train_pool(tracked, pools, fitted):
    train, test = pools
    config = quiet(reporting=ReportingConfig(psi=True))
    with_train = evaluate_model(
        model=fitted,
        metric=mae,
        run_name="with",
        test=test,
        train=train,
        config=config,
    )
    without = evaluate_model(
        model=fitted, metric=mae, run_name="without", test=test, config=config
    )
    assert with_train.model_info is not None and without.model_info is not None
    assert load_psi_baseline(with_train.model_info.model_uri) is not None
    with pytest.raises(FileNotFoundError, match="no PSI baseline"):
        load_psi_baseline(without.model_info.model_uri)
    client = mlflow.MlflowClient()
    reports = {
        name: list_all_artifacts(client, child_of(name).info.run_id)
        for name in ("with", "without")
    }
    assert "psi/scores.json" in reports["with"]
    assert not any(item.startswith("psi/") for item in reports["without"])


def test_lightgbm_booster_from_file_with_shrink_curve(tracked, pools):
    lgb = pytest.importorskip("lightgbm")
    from ml_toolkit.models.lightgbm import LightGBMServingModel

    train, test = pools
    booster = lgb.train(
        {
            "objective": "regression",
            "num_threads": 1,
            "verbosity": -1,
            "min_data_in_leaf": 2,
        },
        lgb.Dataset(train.to_model_input(), label=train.y.to_numpy()),
        num_boost_round=5,
    )
    path = tracked / "old.txt"
    booster.save_model(str(path))
    model = LightGBMServingModel(
        lgb.Booster(model_file=str(path)), numerical_features=["x", "z"]
    )
    result = evaluate_model(
        model=model,
        metric=mae,
        run_name="legacy lgbm",
        test=test,
        train=train,
        config=quiet(reporting=ReportingConfig(on_test=True)),
        model_evaluators=ShrinkCurve(max_points=3),
    )
    assert result.features == ("x", "z")
    child = runs_by_name()["test"]
    logged = mlflow.get_logged_model(result.model_info.model_id)
    assert logged.params["objective"] == "regression"
    artifacts = list_all_artifacts(mlflow.MlflowClient(), child.info.run_id)
    assert any(item.startswith("shrink/") for item in artifacts)
