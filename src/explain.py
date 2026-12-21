"""
SHAP explanations of the fitted pipelines, shared by the client interface (the reasons behind one
prediction) and the explainability analysis (global importance of each feature).

The explanation is computed on the features the final model sees: the pipeline's preprocessing (and
anomaly/selection steps) transform the rows, then SHAP explains the model. Each transformed feature is
mapped back to the column it comes from, so reasons read as "Days since the previous purchase = 40".
Tree models (XGBoost, random forest, gradient boosting) use the exact TreeExplainer; any other model
(e.g. a voting ensemble) uses a permutation explainer on a background sample of training rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from .sklearn_extensions import TrainingOutlierRemoval

_TREE_MODELS = (XGBClassifier, XGBRegressor, RandomForestClassifier, RandomForestRegressor,
                GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
                HistGradientBoostingRegressor, DecisionTreeClassifier, DecisionTreeRegressor)

_STEP_PREFIXES = ("numeric__", "categorical__")

# Features that only mean something together are explained as one: month_sin and month_cos are the two
# coordinates of the month on a circle (src/preprocessing.py, add_calendar_features)
_MERGED_COLUMNS = {"month_sin": "month", "month_cos": "month"}

# Probability-scale trees: their SHAP values add up to P(return); the boosted ones add up in log-odds
_PROBABILITY_TREES = (RandomForestClassifier, DecisionTreeClassifier)

# Names shown to the commercial team; any other column falls back to its own name
FEATURE_LABELS = {
    "total_amount_payable": "Amount of this purchase (EUR)",
    "days_since_previous_purchase": "Days since the previous purchase",
    "customer_tenure_days": "Days as a customer",
    "prior_purchase_count": "Purchases before this one",
    "prior_total_spend": "Total spent before this purchase (EUR)",
    "prior_mean_purchase_value": "Average past purchase (EUR)",
    "prior_std_purchase_value": "Variation in past purchases (EUR)",
    "prior_min_purchase_value": "Smallest past purchase (EUR)",
    "prior_max_purchase_value": "Largest past purchase (EUR)",
    "prior_mean_gap_days": "Average days between purchases",
    "prior_std_gap_days": "Variation in days between purchases",
    **{f"purchase_count_{days}d": f"Purchases in the last {days} days" for days in (30, 90, 180, 365)},
    **{f"spend_{days}d": f"Spent in the last {days} days (EUR)" for days in (30, 90, 180, 365)},
    "purchase_frequency": "Purchases per year",
    "count_trend_90d": "Share of the year's purchases made in the last 90 days",
    "spend_trend_90d": "Share of the year's spend made in the last 90 days",
    "month": "Month of the purchase",
    "spike_month": "Purchase in a peak month",
    "days_to_next_spike": "Days to the next peak month",
    "anomaly_score": "How unusual the purchase is (anomaly score)",
}
_MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def final_model(pipeline: Pipeline):
    """
    The fitted model at the end of the pipeline, without its wrappers. For a log-target regressor the
    returned model predicts log(1 + spend), so its SHAP values add up in log space.
    """
    model = pipeline.steps[-1][1]
    if isinstance(model, TrainingOutlierRemoval):
        model = model.estimator_
    if isinstance(model, TransformedTargetRegressor):
        model = model.regressor_
    return model


def output_units(pipeline: Pipeline) -> str:
    """
    What the SHAP values of this pipeline add up to: "log-odds" or "probability" (of returning) for
    classifiers, "log(1 + spend)" or "EUR" for regressors.
    """
    model = final_model(pipeline)
    if hasattr(model, "predict_proba"):
        return "log-odds" if isinstance(model, _TREE_MODELS) and not isinstance(model, _PROBABILITY_TREES) else "probability"
    last = pipeline.steps[-1][1]
    last = last.estimator_ if isinstance(last, TrainingOutlierRemoval) else last
    return "log(1 + spend)" if isinstance(last, TransformedTargetRegressor) else "EUR"


def transformed_features(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The rows as the final model sees them, with the transformed feature names."""
    head = pipeline[:-1]
    values = head.transform(X)
    try:
        names = head.get_feature_names_out()
    except (AttributeError, ValueError):
        names = [f"feature_{i}" for i in range(values.shape[1])]
    return pd.DataFrame(np.asarray(values, dtype=float), columns=list(names), index=X.index)


def source_column(feature: str) -> str:
    """
    The input column a transformed feature comes from: 'numeric__missingindicator_x' -> 'x',
    'categorical__warehouse=A' (one-hot) -> 'warehouse', 'numeric__month_sin' -> 'month'.
    """
    for prefix in _STEP_PREFIXES:
        if feature.startswith(prefix):
            feature = feature[len(prefix):]
    feature = feature.removeprefix("missingindicator_").split("=", 1)[0]
    return _MERGED_COLUMNS.get(feature, feature)


def readable(column: str) -> str:
    """The name shown to people: 'spend_90d' -> 'Spent in the last 90 days (EUR)', 'warehouse' -> 'Warehouse'."""
    return FEATURE_LABELS.get(column, column.replace("_", " ").strip().capitalize())


def purchase_month(X: pd.DataFrame) -> pd.Series | None:
    """The month (1-12) encoded by month_sin and month_cos, or None when X does not have both."""
    if not {"month_sin", "month_cos"} <= set(X.columns):
        return None
    angle = np.arctan2(X["month_sin"].astype(float), X["month_cos"].astype(float))
    return (np.round(angle / (2 * np.pi) * 12) % 12 + 1).rename("month")


class Explainer:
    """SHAP explainer for one fitted pipeline. `background` (raw feature rows) is only needed for non-tree models."""

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame | None = None, background_rows: int = 200,
                 random_state: int = 42):
        """Picks the SHAP explainer: exact for tree models, sampled from training rows for the others."""
        self.pipeline = pipeline
        self.model = final_model(pipeline)
        self.is_classifier = hasattr(self.model, "predict_proba")
        self.units = output_units(pipeline)
        if isinstance(self.model, _TREE_MODELS):
            self.kind = "tree"
            self.explainer = shap.TreeExplainer(self.model)
        else:
            if background is None:
                raise ValueError("A background sample of training rows is needed to explain a non-tree model.")
            sample = background.sample(min(background_rows, len(background)), random_state=random_state)
            masker = shap.maskers.Independent(transformed_features(pipeline, sample).to_numpy(), max_samples=len(sample))
            predict = (lambda Z: self.model.predict_proba(Z)[:, 1]) if self.is_classifier else self.model.predict
            self.kind = "permutation"
            self.explainer = shap.Explainer(predict, masker, algorithm="permutation")

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """One SHAP value per row and transformed feature (classifiers: towards 'will return')."""
        Z = transformed_features(self.pipeline, X)
        if self.kind == "tree":
            values = self.explainer.shap_values(Z.to_numpy())
            if isinstance(values, list):               # older SHAP: one array per class
                values = values[1]
            values = np.asarray(values)
            if values.ndim == 3:                       # (rows, features, classes)
                values = values[:, :, 1]
        else:
            values = self.explainer(Z.to_numpy(), max_evals=2 * Z.shape[1] + 1).values
        return pd.DataFrame(values, columns=Z.columns, index=X.index)

    def explain_row(self, X_row: pd.DataFrame, cleaned_row: pd.Series | None = None, top_k: int = 3) -> list[dict]:
        """
        The `top_k` features that moved this prediction the most, merged by input column (a value and its
        missing-value indicator count as one reason), each with its value and direction. Columns that did
        not move it are left out, so a model that predicts the same for everyone gives no reasons.
        """
        contributions = self.shap_values(X_row).iloc[0]
        by_column = contributions.groupby(contributions.index.map(source_column)).sum()
        ordered = by_column.reindex(by_column.abs().sort_values(ascending=False).index)
        ordered = ordered[ordered.abs() > 1e-9]
        source = cleaned_row if cleaned_row is not None else X_row.iloc[0]

        reasons = []
        for column, contribution in ordered.head(top_k).items():
            value = self._value(column, X_row, source)
            reasons.append({
                "column": column,
                "label": readable(column),
                "value": None if pd.isna(value) else value,
                "shap": float(contribution),
                "raises": bool(contribution > 0),
            })
        return reasons

    def _value(self, column: str, X_row: pd.DataFrame, source: pd.Series):
        """The value of one reason as a person would read it."""
        if column == "month":
            date, month = source.get("purchase_date"), purchase_month(X_row)
            number = date.month if isinstance(date, pd.Timestamp) else month.iloc[0] if month is not None else np.nan
            return np.nan if pd.isna(number) else _MONTH_NAMES[int(number) - 1]
        if column in source:
            value = source[column]
            return value if column != "spike_month" or pd.isna(value) else "yes" if value else "no"
        # Computed inside the pipeline (anomaly_score): the value the model saw
        Z = transformed_features(self.pipeline, X_row).iloc[0]
        return Z[column] if column in Z else np.nan

    def global_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        """Mean |SHAP| per input column over the rows of X, largest first (for the explainability section)."""
        values = self.shap_values(X)
        merged = values.T.groupby(values.columns.map(source_column)).sum().T
        importance = merged.abs().mean().sort_values(ascending=False)
        return importance.rename("mean_abs_shap").rename_axis("column").reset_index()


def format_value(value) -> str:
    """A short display of a feature value."""
    if value is None:
        return "missing"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value) < 1e6 else f"{value:,.0f}"
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    return str(value)
