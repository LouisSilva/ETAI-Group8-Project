"""
SHAP explanations of the fitted pipelines, shared by the client interface (the reasons behind one
prediction) and the explainability analysis (global importance of each feature).

The explanation is computed on the features the final model sees: the pipeline's preprocessing (and
anomaly/selection steps) transform the rows, then SHAP explains the model. Each transformed feature is
mapped back to the column it comes from, so reasons read as "days since previous purchase = 40".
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
    """The input column a transformed feature comes from ('numeric__missingindicator_x' -> 'x')."""
    for prefix in _STEP_PREFIXES:
        if feature.startswith(prefix):
            feature = feature[len(prefix):]
    return feature.removeprefix("missingindicator_")


def readable(column: str) -> str:
    """'days_since_previous_purchase' -> 'Days since previous purchase'."""
    return column.replace("_", " ").strip().capitalize()


class Explainer:
    """SHAP explainer for one fitted pipeline. `background` (raw feature rows) is only needed for non-tree models."""

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame | None = None, background_rows: int = 200,
                 random_state: int = 42):
        self.pipeline = pipeline
        self.model = final_model(pipeline)
        self.is_classifier = hasattr(self.model, "predict_proba")
        if isinstance(self.model, _TREE_MODELS):
            self.kind = "tree"
            self.explainer = shap.TreeExplainer(self.model)
        else:
            if background is None:
                raise ValueError("A background sample of training rows is needed to explain a non-tree model.")
            sample = background.sample(min(background_rows, len(background)), random_state=random_state)
            masker = transformed_features(pipeline, sample).to_numpy()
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
        missing-value indicator count as one reason), each with its value and direction.
        """
        contributions = self.shap_values(X_row).iloc[0]
        by_column = contributions.groupby(contributions.index.map(source_column)).sum()
        ordered = by_column.reindex(by_column.abs().sort_values(ascending=False).index)
        source = cleaned_row if cleaned_row is not None else X_row.iloc[0]

        reasons = []
        for column, contribution in ordered.head(top_k).items():
            value = source.get(column, np.nan)
            reasons.append({
                "column": column,
                "label": readable(column),
                "value": None if pd.isna(value) else value,
                "shap": float(contribution),
                "raises": bool(contribution > 0),
            })
        return reasons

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
