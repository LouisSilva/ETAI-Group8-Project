import tempfile
from time import perf_counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from .model import build_pipeline
from .evaluation import build_scorers, cross_validate_pipeline
from .tuning import tune_pipeline, nested_cross_validate
from .reports import ClassificationReport, RegressionReport
from .sklearn_extensions import CalendarHorizonSplit


@dataclass
class ExperimentResult:
    selected_pipeline: Pipeline
    report: ClassificationReport | RegressionReport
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

        if tuning_config.get("enabled", False):
            selected_model = model_config["selected_model"]
            search_space = dict(tuning_config["search_spaces"].get(selected_model, {}))
            if not search_space:
                raise ValueError(f"Tuning is enabled, but the selected model '{selected_model!r}' has no search spaces defined in config.yaml.")

            if selection_config.get("enabled", False):
                search_space.update(selection_config.get("search_spaces", {}))

            # With outlier removal, the model is wrapped: model__max_depth -> model__estimator__max_depth
            if outlier_config.get("enabled", False):
                search_space = {
                    (name.replace("model__", "model__estimator__", 1) if name.startswith("model__") else name): spec
                    for name, spec in search_space.items()
                }

            nested_scores, probabilities = nested_cross_validate(
                pipeline,
                X_dev,
                y_clf_dev,
                outer_cv,
                inner_cv,
                scorers,
                selection_metric,
                search_space,
                tuning_config["n_trials"],
                tuning_config["random_state"],
                n_jobs=n_jobs
            )

            pipeline, study = tune_pipeline(
                pipeline,
                X_dev,
                y_clf_dev,
                inner_cv,
                scorers[selection_metric],
                search_space,
                tuning_config["n_trials"],
                tuning_config["random_state"],
                n_jobs=n_jobs
            )

            valid = np.isfinite(probabilities)
            oof_true = y_clf_dev.iloc[valid]
            oof_proba = probabilities[valid]

        # Fit on development data only to inspect selected feature names
        pipeline.fit(X_dev, y_clf_dev)
        selected_features = None
        total_features = None
        selected_min_votes = None

        if selection_config.get("enabled", False):
            feature_names = pipeline.named_steps["prep"].get_feature_names_out()
            if "anomaly" in pipeline.named_steps:   # the anomaly step appends one column (anomaly_score)
                feature_names = pipeline.named_steps["anomaly"].get_feature_names_out(feature_names)
            selector = pipeline.named_steps["select"]
            selected_features = selector.get_feature_names_out(feature_names).tolist()
            total_features = len(feature_names)
            selected_min_votes = selector.min_votes

        report = ClassificationReport(
            run_id=run_id,
            config=config,
            baseline_score=floor_scores["validation"].mean(),
            untuned_scores=untuned_scores,
            development_rows=len(X_dev),
            nested_scores=nested_scores,
            study=study,
            oof_true=oof_true,
            oof_proba=oof_proba,
            total_features=total_features,
            selected_features=selected_features,
            selected_min_votes=selected_min_votes,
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
    come from the `regression` section of config.yaml. Feature selection is off (VoteSelector
    votes with classifiers). Returns an unfitted pipeline.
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
        if tuning_config.get("enabled", False):
            search_space = dict(tuning_config.get("search_spaces", {}).get(model_config["selected_model"], {}))
            if not search_space:
                raise ValueError(f"Regression tuning is enabled, but '{model_config['selected_model']}' has no search space in config.yaml.")

            # The model may be wrapped: log target -> model__regressor__x, outlier removal -> model__estimator__x
            prefix = "model__"
            if outlier_config.get("enabled", False):
                prefix += "estimator__"
            if model_config.get("log_target", False):
                prefix += "regressor__"
            search_space = {
                (name.replace("model__", prefix, 1) if name.startswith("model__") else name): spec
                for name, spec in search_space.items()
            }

            nested_scores, oof_predictions = nested_cross_validate(
                pipeline, X_dev, y_reg_dev, outer_cv, inner_cv, scorers, selection_metric,
                search_space, tuning_config["n_trials"], tuning_config["random_state"], n_jobs=n_jobs,
            )
            pipeline, study = tune_pipeline(
                pipeline, X_dev, y_reg_dev, inner_cv, scorers[selection_metric],
                search_space, tuning_config["n_trials"], tuning_config["random_state"], n_jobs=n_jobs,
            )

        report = RegressionReport(
            run_id=run_id,
            config=config,
            baseline_score=floor_scores["validation"].mean(),
            untuned_scores=untuned_scores,
            development_rows=len(X_dev),
            nested_scores=nested_scores,
            study=study,
        )
        selected_pipeline = clone(pipeline).set_params(memory=None)

    print(f"Experiment complete. Runtime: {(perf_counter() - t0):.2f} seconds")
    return ExperimentResult(selected_pipeline=selected_pipeline, report=report, oof_predictions=oof_predictions)
