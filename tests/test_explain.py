"""Checks the reasons of the client interface (src/explain.py) for every encoder and kind of model Optuna can choose."""
import numpy as np
import pandas as pd
import pytest

from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.analysis import additivity_gap, shap_explanation
from src.explain import Explainer, output_units, readable, source_column, transformed_features
from src.preprocessing import build_preprocessor
from src.sklearn_extensions import AnomalyScore


TestData = tuple[pd.DataFrame, pd.Series, pd.Series, np.typing.NDArray[np.int64]]


@pytest.fixture(scope="module")
def data() -> TestData:
    """Small synthetic dataset with numeric, calendar and categorical columns and missing values."""
    rng = np.random.default_rng(0)
    n, month = 300, rng.integers(1, 13, 300)
    X = pd.DataFrame({
        "purchase_count_90d": rng.integers(0, 12, n).astype(float),
        "spend_90d": rng.gamma(2, 200, n),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
        "spike_month": np.isin(month, [3, 7, 11]).astype(float),
        "warehouse": rng.choice(["A", "B_1", "C"], n),
        "payment_type": rng.choice(["card", "cash"], n),
    })
    X.loc[::10, "spend_90d"] = np.nan
    X.loc[5::10, "warehouse"] = np.nan
    score = X["purchase_count_90d"] / 4 + X["warehouse"].eq("A") * 2 + X["month_sin"]
    y = (score + rng.normal(0, 0.5, n) > score.median()).astype(int)
    spend = np.exp(score + 3)
    return X, y, spend, month


def fit(
    X: pd.DataFrame,
    y: pd.Series,
    model: BaseEstimator,
    encoder: str = "target",
    anomaly: bool = False
) -> Pipeline:
    """Fits the project's preprocessing and the given model on the synthetic data."""
    prep = build_preprocessor({
        "scaler": "robust", "encoder": encoder, "random_state": 0,
        "target_type": "binary" if set(np.unique(y)) == {0, 1} else "continuous",
        "numeric_imputation": {"simple_imputer": {"add_indicator": True}},
        "categorical_imputation": {"simple_imputer": {"add_indicator": True}},
        "numeric_features": X.select_dtypes("number").columns.tolist(), "categorical_features": ["warehouse", "payment_type"],
    })
    steps = [("prep", prep)] + ([("anomaly", AnomalyScore(method="lof", n_neighbors=20))] if anomaly else [])
    return Pipeline(steps + [("model", model)]).fit(X, y)


@pytest.mark.parametrize("encoder", ["target", "count", "onehot", "ordinal"])
def test_every_feature_maps_back_to_an_input_column(data: TestData, encoder: str) -> None:
    """Every transformed feature maps back to an input column, for every encoder."""
    X, y, _, _ = data
    pipeline = fit(X, y, HistGradientBoostingClassifier(max_iter=10), encoder)
    sources = {source_column(name) for name in transformed_features(pipeline, X.head(2)).columns}
    assert sources == set(X.columns) - {"month_sin", "month_cos"} | {"month"}


def test_reasons_read_as_the_purchase(data: TestData) -> None:
    """Reasons show the purchase's own values and readable labels."""
    X, y, _, month = data
    pipeline = fit(X, y, HistGradientBoostingClassifier(max_iter=30), "count", anomaly=True)
    reasons = {r["column"]: r for r in Explainer(pipeline).explain_row(X.iloc[[1]], top_k=20)}
    assert reasons["warehouse"]["value"] == X["warehouse"].iloc[1]
    assert reasons["purchase_count_90d"]["label"] == "Purchases in the last 90 days"
    assert pd.Timestamp(2000, int(month[1]), 1).strftime("%b") == reasons["month"]["value"]
    assert reasons["anomaly_score"]["value"] is not None
    assert readable("warehouse") == "Warehouse"


def test_a_model_without_preferences_gives_no_reasons(data: TestData) -> None:
    """A model that ignores the features gives no reasons."""
    X, y, _, _ = data
    pipeline = fit(X, y, DummyClassifier(strategy="prior"))
    assert Explainer(pipeline, background=X).explain_row(X.iloc[[0]]) == []


@pytest.mark.parametrize("model, units", [
    (HistGradientBoostingClassifier(max_iter=20), "log-odds"),
    (RandomForestClassifier(n_estimators=10, random_state=0), "probability"),
    (LogisticRegression(), "probability"),
    (TransformedTargetRegressor(HistGradientBoostingRegressor(max_iter=20), func=np.log1p, inverse_func=np.expm1), "log(1 + spend)"),
    (RandomForestRegressor(n_estimators=10, random_state=0), "EUR"),
])
def test_shap_values_add_up_in_the_stated_units(data: TestData, model: BaseEstimator, units: str) -> None:
    """SHAP values add up to the prediction, in the units the explainer states."""
    X, y, spend, _ = data
    pipeline = fit(X, spend if units in ("log(1 + spend)", "EUR") else y, model)
    assert output_units(pipeline) == units
    rows = X.head(10)
    assert additivity_gap(shap_explanation(Explainer(pipeline, background=X), pipeline, rows), pipeline, rows) < 1e-3
