"""
One training experiment per task, on the development set only. Each experiment scores, on the
same chronological folds:

1. a dummy model, the floor any model must beat;
2. the pipeline with the settings of config.yaml (untuned);
3. when tuning is on, nested cross-validation of the Optuna search (an honest estimate of
   "tune, then refit"), then a final search on the whole development set.

It returns the selected pipeline, unfitted, and its report. main.py then scores it once on the
held-out test set and refits it on all the labelled data.
"""
import tempfile
from time import perf_counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from .model import build_pipeline
from .evaluation import build_scorers, cross_validate_pipeline
from .tuning import PipelineSearch, tune_pipeline, nested_cross_validate
from .reports import BaseReport, ClassificationReport, RegressionReport
from .sklearn_extensions import CalendarHorizonSplit


def feature_selection_details(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series
) -> dict:
    """Inspect features selected when fitted on the development data."""
    if "select" not in pipeline.named_steps:
        return {}

    # Fit everything up to and including feature selection
    features = clone(pipeline[:-1]).fit(X, y)
    selector = features.named_steps["select"]

    return {
        "total_features": len(selector.get_support()),
        "selected_features": features.get_feature_names_out().tolist(),
        "selected_min_votes": selector.min_votes,
    }


@dataclass
class ExperimentResult:
    """The selected pipeline (unfitted), its report and, for regression, the out-of-fold predictions."""
    selected_pipeline: Pipeline
    report: BaseReport
    oof_predictions: np.ndarray | None = None   # out-of-fold predictions of the reported CV (regression: spend range)


def run_classification_experiment(
    X_dev: pd.DataFrame,
    y_clf_dev: pd.Series,
    config: dict,
    run_id: str,
) -> ExperimentResult:
    """Evaluate and tune using development data only; return an unfitted pipeline."""
    print(f"Starting classification experiment...")

    t0 = perf_counter()

    preprocessing_config = config["preprocessing"]
    cv_config = config["cv"]
    task_config = config["tasks"]["classification"]

    model_config = task_config["models"]
    selection_config = task_config["feature_selection"]
    anomaly_config = task_config.get("anomaly", {})
    outlier_config = task_config.get("outlier_removal", {})
    tuning_config = task_config.get("tuning", {})

    selection_metric = task_config["selection_metric"]
    scorers = build_scorers(task_config["metrics"])
    n_jobs = cv_config.get("n_jobs", 1)

    outer_cv = CalendarHorizonSplit(
        date_column="purchase_date",
        horizon_length_days=cv_config["horizon_length_days"],
        validation_length_days=cv_config["validation_length_days"],
        n_splits=cv_config["outer_splits"]
    )

    inner_cv = CalendarHorizonSplit(
        date_column="purchase_date",
        horizon_length_days=cv_config["horizon_length_days"],
        validation_length_days=cv_config["validation_length_days"],
        n_splits=cv_config["inner_splits"]
    )

    with tempfile.TemporaryDirectory(prefix="pipeline_cache_") as cache_dir:
        pipeline = build_pipeline(
            preprocessing_config,
            model_config,
            selection_config=selection_config,
            anomaly_config=anomaly_config,
            outlier_config=outlier_config,
            memory=cache_dir,
            task="classification"
        )
        pipeline.verbose = config["debug"].get("pipeline_verbose_enabled", False)

        # Baseline/floor CV
        floor_pipeline = build_pipeline(
            preprocessing_config,
            {
                "selected_model": "dummy_classifier",
                "dummy_classifier": model_config["dummy_classifier"]
            },
            task="classification"
        )

        floor_scores, _ = cross_validate_pipeline(
            floor_pipeline,
            X_dev,
            y_clf_dev,
            outer_cv,
            {selection_metric: scorers[selection_metric]},
            selection_metric,
            n_jobs
        )

        # Untuned CV
        untuned_scores, _ = cross_validate_pipeline(
            pipeline,
            X_dev,
            y_clf_dev,
            outer_cv,
            scorers,
            selection_metric,
            n_jobs,
        )

        # Optional nested tuning
        study = None
        nested_scores = None
        oof_true = None
        oof_proba = None

        report_config = config
        if tuning_config.get("enabled", False):
            # Optuna chooses the pipeline options, the model and its hyperparameters (see PipelineSearch)
            search = PipelineSearch(config, "classification", memory=cache_dir)

            nested_scores, probabilities = nested_cross_validate(
                search,
                X_dev,
                y_clf_dev,
                outer_cv,
                inner_cv,
                scorers,
                selection_metric,
                tuning_config["n_trials"],
                tuning_config["random_state"],
                n_jobs=n_jobs
            )

            pipeline, study, report_config = tune_pipeline(
                search,
                X_dev,
                y_clf_dev,
                inner_cv,
                scorers[selection_metric],
                tuning_config["n_trials"],
                tuning_config["random_state"],
                n_jobs=n_jobs
            )

            valid = np.isfinite(probabilities)
            oof_true = y_clf_dev.iloc[valid]
            oof_proba = probabilities[valid]

        report = ClassificationReport(
            run_id=run_id,
            config=report_config,   # with tuning: the options of the best trial
            baseline_score=floor_scores["validation"].mean(),
            untuned_scores=untuned_scores,
            development_rows=len(X_dev),
            nested_scores=nested_scores,
            study=study,
            oof_true=oof_true,
            oof_proba=oof_proba,
            **feature_selection_details(pipeline, X_dev, y_clf_dev),
        )

        # Remove the cache location and fitted state before returning
        selected_pipeline = clone(pipeline).set_params(memory=None)

    print(f"Experiment complete. Runtime: {(perf_counter() - t0):.2f} seconds")
    return ExperimentResult(selected_pipeline=selected_pipeline, report=report)



def run_regression_experiment(
    X_dev: pd.DataFrame,
    y_reg_dev: pd.Series,
    config: dict,
    run_id: str,
) -> ExperimentResult:
    """
    Regression counterpart of `run_classification_experiment`, for `spend_next_90d`: same
    chronological CV and tuning, on the development purchases with a known spend only. Settings
    come from the `regression` section of config.yaml. Feature selection uses the regression
    voters of VoteSelector (Lasso instead of logistic regression). Returns an unfitted pipeline.
    """
    print("Starting regression experiment...")
    t0 = perf_counter()

    preprocessing_config = config["preprocessing"]
    cv_config = config["cv"]
    task_config = config["tasks"]["regression"]

    model_config = task_config["models"]
    selection_config = task_config["feature_selection"]
    anomaly_config = task_config.get("anomaly", {})
    outlier_config = task_config.get("outlier_removal", {})
    tuning_config = task_config.get("tuning", {})

    selection_metric = task_config["selection_metric"]
    scorers = build_scorers(task_config["metrics"])
    n_jobs = cv_config.get("n_jobs", 1)

    def calendar_cv(n_splits):
        """Chronological splitter with the CV settings of config.yaml."""
        return CalendarHorizonSplit(
            date_column="purchase_date",
            horizon_length_days=cv_config["horizon_length_days"],
            validation_length_days=cv_config["validation_length_days"],
            n_splits=n_splits,
        )
    outer_cv, inner_cv = calendar_cv(cv_config["outer_splits"]), calendar_cv(cv_config["inner_splits"])

    with tempfile.TemporaryDirectory(prefix="pipeline_cache_") as cache_dir:
        pipeline = build_pipeline(
            preprocessing_config,
            model_config,
            selection_config=selection_config,
            anomaly_config=anomaly_config,
            outlier_config=outlier_config,
            memory=cache_dir,
            task="regression"
        )

        # Floor: a model predicting the training mean (or median) spend
        floor_pipeline = build_pipeline(
            preprocessing_config,
            {
                "selected_model": "dummy_regressor",
                "dummy_regressor": model_config["dummy_regressor"]
            },
            task="regression"
        )

        floor_scores, _ = cross_validate_pipeline(
            floor_pipeline, X_dev, y_reg_dev, outer_cv,
            {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs,
        )

        untuned_scores, oof_predictions = cross_validate_pipeline(
            pipeline, X_dev, y_reg_dev, outer_cv, scorers, selection_metric, n_jobs,
        )

        study = None
        nested_scores = None
        report_config = config
        if tuning_config.get("enabled", False):
            # Optuna chooses the pipeline options, the model and its hyperparameters (see PipelineSearch)
            search = PipelineSearch(config, "regression", memory=cache_dir)

            nested_scores, oof_predictions = nested_cross_validate(
                search, X_dev, y_reg_dev, outer_cv, inner_cv, scorers, selection_metric,
                tuning_config["n_trials"], tuning_config["random_state"], n_jobs=n_jobs,
            )

            pipeline, study, report_config = tune_pipeline(
                search, X_dev, y_reg_dev, inner_cv, scorers[selection_metric],
                tuning_config["n_trials"], tuning_config["random_state"], n_jobs=n_jobs,
            )

        report = RegressionReport(
            run_id=run_id,
            config=report_config,   # with tuning: the options of the best trial
            baseline_score=floor_scores["validation"].mean(),
            untuned_scores=untuned_scores,
            development_rows=len(X_dev),
            nested_scores=nested_scores,
            study=study,
            **feature_selection_details(pipeline, X_dev, y_reg_dev)
        )
        selected_pipeline = clone(pipeline).set_params(memory=None)

    print(f"Experiment complete. Runtime: {(perf_counter() - t0):.2f} seconds")
    return ExperimentResult(selected_pipeline=selected_pipeline, report=report, oof_predictions=oof_predictions)
