"""
The models and the full pipeline. `build_pipeline` chains, in this order: preprocessing ->
optional anomaly score -> optional feature selection -> model (optionally wrapped to remove
training outliers, and for regression to work on the log of the spend). Every step is fitted on
the training rows only, so the same pipeline runs in cross-validation and on new purchases.
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

from .preprocessing import build_preprocessor
from .sklearn_extensions import AnomalyScore, TrainingOutlierRemoval, VoteSelector


def adaboost(max_depth: int = 1, **params) -> AdaBoostClassifier:
    """
    AdaBoost over decision trees of depth `max_depth` (1 = stumps); `params` go to
    AdaBoostClassifier. The trees' depth is tuned as `model__estimator__max_depth`.
    """
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def oblique_random_forest(
    n_estimators: int = 100,
    n_components: int = 10,
    density="auto",
    random_state=None,
    n_jobs=None,
    **tree_params
) -> BaggingClassifier:
    """
    A forest of oblique trees: each tree is fit on a bootstrap sample, on `n_components`
    random sparse linear combinations of the features (a new set per tree), so its splits are
    hyperplanes. `tree_params` go to every tree (`max_features` defaults to "sqrt"). Tuned as
    `model__estimator__tree__<param>` and `model__estimator__project__<param>`.
    """
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])

    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs)


_CLASSIFIERS = {
    "dummy_classifier": DummyClassifier, # always predicts the most frequent class
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}


_REGRESSORS = {
    "dummy_regressor": DummyRegressor,   # always predicts the mean (or the median)
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}


def build_model(model_config: dict, task: str = "classification"):
    """
    Builds the model named by `selected_model`, with its parameters from `model_config`. For
    regression with `log_target`, the model is fitted on log(1 + spend) and predicts in euros.
    """
    registries = {
        "classification": _CLASSIFIERS,
        "regression": _REGRESSORS,
    }

    registry = registries[task]
    selected_model = model_config["selected_model"]
    params = model_config.get(selected_model, {})
    model = registry[selected_model](**params)

    # Regression only: fit on log(1 + y) and transform predictions back to euros (EDA 2.1).
    # The model's hyperparameters are then tuned as model__regressor__<param>.
    if task == "regression" and model_config.get("log_target", False):
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return model


def build_pipeline(
    preprocessing_config: dict,
    model_config: dict,
    selection_config: dict = None,
    anomaly_config: dict = None,
    outlier_config: dict = None,
    memory=None,
    task: str = "classification"
) -> Pipeline:
    """
    The estimator that is cross-validated, tuned and refit: preprocessing, the anomaly score and
    feature selection (each if enabled), then the model (wrapped by outlier removal if enabled), as
    one Pipeline, so every learned step is re-fit on the training part of each fold. Step names address hyperparameters from outside
    (`model__max_depth`, `select__min_votes`). `memory` (a folder) caches the fitted
    preprocessing and selection steps: a fit on the same rows with the same settings is
    reused instead of repeated, so tuning the model doesn't refit them in every trial.
    """
    steps = [("prep", build_preprocessor(preprocessing_config))]

    if anomaly_config and anomaly_config.get("enabled", False):
        steps.append(("anomaly", AnomalyScore(
            method=anomaly_config["method"],
            n_neighbors=anomaly_config.get("n_neighbours", 20),
            random_state=anomaly_config.get("random_state")
        )))

    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", VoteSelector(
            task=task,
            min_votes=selection_config.get("min_votes", 2),
            lasso_C=selection_config.get("lasso_C", 0.01),
            lasso_alpha=selection_config.get("lasso_alpha", 0.01),
            random_state=selection_config.get("random_state")
        )))

    model = build_model(model_config, task)
    if outlier_config and outlier_config.get("enabled", False):
        model = TrainingOutlierRemoval(
            model,
            eps_quantile=outlier_config.get("eps_quantile", 0.95),
            min_samples=outlier_config.get("min_samples", 10)
        )

    steps.append(("model", model))
    return Pipeline(steps, memory=memory)



def build_task_pipeline(config: dict, task: str, memory=None) -> Pipeline:
    """`build_pipeline` with every setting read from the full config, for `task` (classification / regression)."""
    task_config = config["tasks"][task]
    return build_pipeline(
        config["preprocessing"],
        task_config["models"],
        selection_config=task_config.get("feature_selection"),
        anomaly_config=task_config.get("anomaly"),
        outlier_config=task_config.get("outlier_removal"),
        memory=memory,
        task=task,
    )
