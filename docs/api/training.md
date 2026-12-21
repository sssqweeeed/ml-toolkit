# Training

`train_model` runs validation, optional feature selection and parameter tuning,
then fits a main model and evaluates optional test data. A
[splitter](splitting.md) supplies the rows for each fit.

## Run a holdout experiment

Run this page from an installed repository checkout after
`python -m examples.prepare_data --dataset bike`. The shared
`examples.training_setup.prepare_training` loads all 17,379 original
[UCI Bike Sharing hours](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
from 2011–2012, with eleven weather/calendar features, rental counts as targets
and unit weights. Inputs exclude count components that reveal the target.
It configures a local `mlflow.db` and disables automatic model packaging.
The model uses a Poisson loss; predictions are rentals per recorded hour.

<!-- example: training-holdout -->

```python
from examples.training_setup import prepare_training
from ml_toolkit import train_model
from ml_toolkit.metrics import metrics_frequency
from ml_toolkit.models import CatBoostLogLinkRegressionModel
from ml_toolkit.training import Holdout

data, params, config = prepare_training()
splitter = Holdout(data, val_size=0.25, test_size=0.2)
result = train_model(
    splitter=splitter,
    params=params,
    model_factory=CatBoostLogLinkRegressionModel,
    metric=metrics_frequency,
    run_name="frequency-holdout",
    config=config,
)
print(
    "Validation Poisson deviance:",
    round(result.validation.mean_metrics["mean_poisson_deviance"], 4),
)
assert result.test_metrics is not None
print(
    "Test Poisson deviance:",
    round(result.test_metrics["mean_poisson_deviance"], 4),
)
```

<!-- output: training-holdout -->
```text
Validation Poisson deviance: 118.8938
Test Poisson deviance: 111.7045
```
<!-- /output -->

The latest 20% of rows are test; the last 25% of the remaining rows are
validation. This `Holdout` uses all non-test rows for its test-stage fit. Fractions
round upward. The workflow logs metrics and configuration to MLflow.

## Understand the run

1. Consume each validation pair in the splitter's iterator order.
2. Select columns and tune parameters when those extensions are supplied.
3. Fit the validation model and run enabled [prediction reports](../evaluation/index.md) and
   [data analysis](../data-analysis/index.md).
4. Request `splitter.get_test()` once and fit a fresh main model on its `train`,
   including former validation and gap rows, and evaluate its optional `heldout`
   as test. This stage is `test` when heldout exists, otherwise `final_fit`.
5. With `fit_on_test=True`, request `splitter.get_final()` after test evaluation
   and fit a separate model on that full pool, including test.

The last yielded validation split supplies the final features, parameters,
iteration budget and classification threshold. The splitter determines final
training rows; they need not match the last validation train. The workflow
obtains the main training/test pair after validation; your splitter owns sample
separation. Requesting `fit_on_test=True` without test raises `ValueError` at that
point, before the main fit. Validation fits and their MLflow runs have already
completed. [Reporting stage flags](configuration.md)
control additional reports; primary metrics always run.

## Use the result

| Result | Meaning |
| --- | --- |
| `result.model` | Main adapter fitted on all non-test rows, or all rows when test is absent |
| `result.final_model` | Additional model including test when `fit_on_test=True`, otherwise `None` |
| `result.params` | Last validation split's refit settings, shared by both models |
| `result.features` | Selected columns in fitted order |
| `result.validation.splits` | Validation results in execution order |
| `result.validation.mean_metrics` | Mean validation metrics across splits |
| `result.test_metrics` | Independent test metrics from the main model, or `None` without test |
| `result.feature_selection`, `result.tuning` | Last split's optional search results |

Selection and tuning scores measure the data used to choose settings. The
optional test scores describe independent held-out performance. Evaluator and
analyzer metrics are logged separately and are not part of these result summaries.

## Optionally train including test

`TrainingConfig(fit_on_test=True)` adds a fresh fit on all eligible data after
independent test evaluation. Both models reuse the last validation split's
features, iteration budget, threshold and parameters, without another search.
Learned baselines and inflation state are fitted anew for each model.

| Test sample | fit_on_test | Stages after validation | model | final_model |
| --- | --- | --- | --- | --- |
| Present | False | test | All non-test rows | None |
| Present | True | test, then final_fit | All non-test rows | All eligible rows |
| Absent | False | final_fit | All eligible rows | None |
| Absent | True | ValueError after validation, before the main fit | — | — |

For example, reuse the holdout setup above:

<!-- example: training-including-test -->

```python
from dataclasses import replace

full_result = train_model(
    splitter=splitter,
    params=params,
    model_factory=CatBoostLogLinkRegressionModel,
    metric=metrics_frequency,
    run_name="frequency-including-test",
    config=replace(config, fit_on_test=True),
)
assert full_result.final_model is not None
```

`test_metrics` always belongs to the main model and is never replaced with
in-sample scores from the additional model. `final_fit` logs train metrics and
applicable train-only custom reports; held-out comparisons are skipped.
`ReportingConfig.on_test` and `on_final_fit` independently enable additional
reports; primary metrics are always calculated.

`TrackingConfig.log_test_model` controls test-stage packaging, and
`log_final_model` controls final_fit packaging, including the no-test case.
Both default to True. `registered_model_name` applies to the additional model
when `fit_on_test` is enabled, otherwise to the main model. An unlogged target
raises `ValueError` instead of skipping registration: `fit_on_test` needs
`log_final_model`; otherwise a test sample needs `log_test_model` and no test
sample needs `log_final_model`.

## Evaluate an already trained model

`evaluate_model` logs a model you already have, for example a legacy model, as
an ordinary MLflow run: same parameters, metrics, reports and packaged model
as `train_model`, but nothing is fitted. Wrap the model in a fitted adapter, give
it the held-out rows, and describe what is known about its training data.
Here the model from the holdout recipe stands in for the old one. Its training
facts are written by hand, as you would record them for a model whose training
data you no longer have; if you still have that data, pass it as `train=pool`
instead (see the modes below):

<!-- example: training-pretrained -->

```python
from datetime import datetime

from ml_toolkit.training import TrainingDataInfo, evaluate_model

old = evaluate_model(
    model=result.model,
    metric=metrics_frequency,
    run_name="old model",
    test=splitter.get_test().heldout,
    train_info=TrainingDataInfo(
        n_rows=13_903,
        date_start=datetime(2011, 1, 1),
        date_end=datetime(2012, 8, 7, 11),
        note="Poisson model from the holdout recipe",
    ),
    config=config,
)
assert old.test_metrics is not None
print(
    "Test Poisson deviance:",
    round(old.test_metrics["mean_poisson_deviance"], 4),
)
```

<!-- output: training-pretrained -->
```text
Test Poisson deviance: 111.7045
```
<!-- /output -->

The test deviance equals the holdout recipe's, because the same model scores the
same rows. The run `old model` carries the tags and `configuration/` files, and
its `test` child run holds the parameters and metrics, just like a trained run.
Pass `datetime` values to `TrainingDataInfo` when the pool's time column is a
Datetime, so the logged strings match those of pool-derived dates. Dates must be
naive: they compare with pool timestamps as wall-clock values, and a `date`
means midnight.

The training data of the old model can be described in three ways, which are
mutually exclusive:

| Mode | Arguments | Parent tag `ml_toolkit.train_data` | In the `test` run |
| --- | --- | --- | --- |
| Pool | `train=pool` | `pool` | `train_n_rows`, `train_date_start`, `train_date_end`, `train/<metric>`, PSI baseline |
| Manual | `train_info=TrainingDataInfo(...)` | `manual` | only the given `train_*` parameters; no train metrics or PSI |
| None | neither | `none` | no `train_*` facts |

A `note` in `TrainingDataInfo` is logged as the `ml_toolkit.train_data_note`
tag. Every run is tagged `ml_toolkit.source=pretrained`. Passing both `train` and
`train_info` raises `ValueError`, as does a `train` pool that does not end before
the test sample starts. A `train_info.date_end` at or after the test start only
logs a warning, since you may know better than the dates. Reports that compare a
training pool with a held-out pool, and the PSI baseline, need the `train` pool
and are skipped without it.

Pools are used as given: the PSI baseline packaged with the model and the PSI,
data-analyzer and permutation reports cover every pool feature, so narrow the
pools with `select_features` to restrict them. `configuration/resolved.json`
holds the native features and a null `validation_split`, without model
parameters. Model hyperparameters are stored with the logged model, not as run
parameters.

Without `test`, the run has a single `final_fit` child run. Pass only `sample`
to package the model, with no scoring; set `TrackingConfig.log_final_model=False`
to log nothing. Tuning and `fit_on_test` are rejected. A native LightGBM file
works the same way: load it with `lightgbm.Booster(model_file=...)`, wrap it
in `LightGBMServingModel(booster, numerical_features=[...],
cat_features=[...])` and pass the wrapper as `model`.

## Configure the workflow

Pass a [model factory](models.md), [metric](metrics.md) and prepared splitter.
`TrainingConfig` controls tuning, shared reporting and packaging. The
[task recipes](../configuration.md) show complete combinations.

Training shows stage progress and an evaluation summary by default. Use
`TrainingConfig(verbosity="verbose")` for split sizes, date ranges, per-split
metrics and tuning trials, or `TrainingConfig(verbosity="silent")` to disable
automatic ml-toolkit output. With an existing configuration, use
`replace(config, verbosity="verbose")`. See the
[four verbosity levels](configuration.md#console-verbosity) for details and
their relationship to Python logging and backend output.

| Need | Guide |
| --- | --- |
| Holdout, time-series CV or custom windows | [Data splitting](splitting.md) |
| Select columns or provide a ranker | [Feature selection](feature-selection.md) |
| Supply an Optuna search space or a standalone objective | [Parameter tuning](tuning.md) |
| Add prediction reports or custom metrics/artifacts | [Evaluation](../evaluation/index.md) |
| Analyze feature distributions and drift | [Data analysis](../data-analysis/index.md) |
| Implement a training adapter | [Models](models.md) |
| Save, reload or inspect MLflow artifacts | [Tracking](tracking.md) |

## API reference

### Workflow

::: ml_toolkit.training.train_model

::: ml_toolkit.training.evaluate_model

### Results

::: ml_toolkit.training.TrainingResult
    options:
      members: []

::: ml_toolkit.training.ValidationResult
    options:
      members: [mean_metrics, last_split]

::: ml_toolkit.training.SplitResult
    options:
      members: []

::: ml_toolkit.training.TrainingDataInfo
    options:
      members: []

::: ml_toolkit.training.ModelEvaluation
    options:
      members: []
