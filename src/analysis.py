"""
Helpers for the explainability and open-ended analysis (notebooks/Explainability.ipynb).

Explanations (SHAP, LIME) use the saved final pipelines, the ones the client interface serves. Every
check of correctness (calibration, spend-range coverage, segment back-test, threshold sweep) uses a copy of
the pipeline refitted on the development rows only and scored on the held-out rows, as `holdout_scores`
does in src/evaluation.py: the saved pipelines were fitted on the held-out rows too.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_score, recall_score

from .cleaning import apply_row_removals, clean_dataset
from .client import incentive_gain
from .data import join_clients, load_data
from .explain import Explainer, final_model, output_units, purchase_month, source_column, transformed_features
from .preprocessing import add_features, development_test_split, split_features_target


@dataclass
class LabelledSplits:
    """train.csv after the training steps of main.py, split as in training (development / held-out test)."""
    raw: pd.DataFrame          # train.csv as read, before the client join and the cleaning
    cleaned: pd.DataFrame      # after the client join, cleaning, row removals and feature engineering
    X: pd.DataFrame
    y_clf: pd.Series
    y_reg: pd.Series
    X_dev: pd.DataFrame
    X_test: pd.DataFrame
    y_clf_dev: pd.Series
    y_clf_test: pd.Series
    y_reg_dev: pd.Series
    y_reg_test: pd.Series

    def raw_rows(self, X_part: pd.DataFrame) -> pd.DataFrame:
        """The raw train.csv rows of `X_part`, matched by ID and in the order of `X_part` (input for Client.score)."""
        ids = self.cleaned.loc[X_part.index, "ID"]
        raw = self.raw.drop_duplicates("ID")   # duplicate rows share an ID; training keeps one of them
        positions = pd.Index(raw["ID"]).get_indexer(ids)
        if (positions < 0).any():
            raise KeyError("Some rows have no ID in train.csv")
        return raw.iloc[positions].reset_index(drop=True)


def load_labelled_splits(config: dict) -> LabelledSplits:
    """Same steps as `train_classification` in main.py, from train.csv to the development / test split."""
    raw = load_data(config["data"]["csv_paths"]["train"])
    clients = load_data(config["data"]["csv_paths"]["clients"])
    cleaned = clean_dataset(join_clients(raw, clients, **config["data"]["join_clients"]), config["cleaning"])
    apply_row_removals(cleaned, config["cleaning"]["row_removals"])
    cleaned = add_features(cleaned, config["preprocessing"])

    X, y_clf, y_reg = split_features_target(cleaned, config)
    X_dev, X_test, y_clf_dev, y_clf_test, y_reg_dev, y_reg_test = development_test_split(X, y_clf, y_reg, config["split"])
    return LabelledSplits(raw, cleaned, X, y_clf, y_reg, X_dev, X_test, y_clf_dev, y_clf_test, y_reg_dev, y_reg_test)


def returners(y_clf: pd.Series, y_reg: pd.Series) -> pd.Series:
    """Rows of customers who returned and have a known spend (the regression rows)."""
    return y_clf.eq(1) & y_reg.notna()


def refit_on_development(pipeline, X_dev: pd.DataFrame, y_dev: pd.Series, seed: int | None = 42):
    """
    An unfitted copy of `pipeline` (same settings), fitted on the development rows only. With `seed`, every
    random_state left unset is seeded, so two refits give the same model: estimator parameters (e.g. the
    iterative imputer) and shuffled CV splitters held as parameters (the target encoder's cross-fitting
    folds). Training seeds these through `preprocessing.random_state` in config.yaml when it is set.
    """
    copy = clone(pipeline)
    if seed is not None:
        params = copy.get_params()
        copy.set_params(**{name: seed for name, value in params.items()
                           if name.endswith("random_state") and value is None})
        for value in params.values():
            if hasattr(value, "split") and getattr(value, "shuffle", False) and getattr(value, "random_state", 0) is None:
                value.random_state = seed   # the copy's own splitter: clone deep-copies non-estimator parameters
    return copy.fit(X_dev, y_dev)


# ----- Explanations ----- #

def merge_by_column(values: pd.Series) -> pd.Series:
    """Attributions per transformed feature -> per input column (a value and its missing indicator add up)."""
    return values.groupby(values.index.map(source_column)).sum()


def base_value(explainer: Explainer, pipeline, X: pd.DataFrame) -> float:
    """
    The SHAP base value: the model output that the SHAP values of a row add up from. Tree classifiers
    with a margin (XGBoost, gradient boosting) work in log-odds; log-target regressors in log(1 + spend).
    """
    if explainer.kind == "tree":
        return float(np.atleast_1d(explainer.explainer.expected_value)[-1])
    Z = transformed_features(pipeline, X.iloc[:1]).to_numpy()
    return float(np.atleast_1d(explainer.explainer(Z, max_evals=2 * Z.shape[1] + 1).base_values)[0])


def shap_explanation(explainer: Explainer, pipeline, X: pd.DataFrame):
    """
    A `shap.Explanation` per input column (a value and its missing indicator merged), ready for SHAP's
    plots. Feature values are the input values for numeric columns (readable axes) and the encoded values
    for categorical ones (SHAP's plots need numbers to colour by).
    """
    import shap
    from .explain import readable

    values = explainer.shap_values(X)
    merged = values.T.groupby(values.columns.map(source_column)).sum().T
    Z = transformed_features(pipeline, X)
    encoded = Z.T.groupby(Z.columns.map(source_column)).first().T   # first = the value, before its indicator
    data = pd.DataFrame({
        column: (pd.to_numeric(X[column], errors="coerce") if column in X and pd.api.types.is_numeric_dtype(X[column])
                 else encoded[column])
        for column in merged.columns
    }, index=X.index)
    month = purchase_month(X)
    if "month" in data and month is not None:
        data["month"] = month
    return shap.Explanation(values=merged.to_numpy(), base_values=np.full(len(X), base_value(explainer, pipeline, X)),
                            data=data.to_numpy(dtype=float), feature_names=[readable(c) for c in merged.columns])


def additivity_gap(explanation, pipeline, X: pd.DataFrame) -> float:
    """
    Largest distance, over the rows of X, between base value + SHAP values and the model's own output in the
    same units (`output_units`), relative to the size of that output when it is above 1.
    """
    units = output_units(pipeline)
    output = pipeline.predict_proba(X)[:, 1] if units in ("log-odds", "probability") else pipeline.predict(X)
    if units == "log-odds":
        output = np.log(output / (1 - output))
    elif units == "log(1 + spend)":
        output = np.log1p(output)
    total = explanation.base_values + explanation.values.sum(axis=1)
    return float(np.max(np.abs(total - output) / np.maximum(1, np.abs(output))))


class LimeExplainer:
    """
    LIME for one fitted pipeline, on the features the final model sees (as SHAP in src/explain.py), with
    weights merged by input column. Classifiers: weights towards P(return); log-target regressors: towards
    log(1 + spend). `X_background` (raw feature rows) sets the feature distributions LIME samples from.
    """

    def __init__(self, pipeline, X_background: pd.DataFrame, num_samples: int = 2000, random_state: int = 42):
        """Sets up LIME on the preprocessed training rows, so it perturbs the features the model sees."""
        from lime.lime_tabular import LimeTabularExplainer

        self.pipeline = pipeline
        self.model = final_model(pipeline)
        self.is_classifier = hasattr(self.model, "predict_proba")
        self.num_samples = num_samples
        background = transformed_features(pipeline, X_background)
        self.columns = background.columns
        self.explainer = LimeTabularExplainer(
            background.to_numpy(), feature_names=list(self.columns),
            mode="classification" if self.is_classifier else "regression",
            discretize_continuous=True, random_state=random_state,
        )

    def explain(self, X_row: pd.DataFrame) -> pd.Series:
        """LIME weight per input column for one row."""
        row = transformed_features(self.pipeline, X_row).to_numpy()[0]
        predict = self.model.predict_proba if self.is_classifier else self.model.predict
        explanation = self.explainer.explain_instance(row, predict, num_features=len(self.columns),
                                                      num_samples=self.num_samples,
                                                      **({"labels": (1,)} if self.is_classifier else {}))
        # Key 1 in both modes: for classifiers the "will return" class; for regression LIME keeps the
        # weights under key 1 and their negation under key 0
        weights = dict(explanation.as_map()[1])
        series = pd.Series({self.columns[i]: w for i, w in weights.items()}).reindex(self.columns, fill_value=0.0)
        return merge_by_column(series)


def lime_explanation(pipeline, X_background: pd.DataFrame, X_row: pd.DataFrame,
                     num_samples: int = 2000, random_state: int = 42) -> pd.Series:
    """LIME weights for one row (builds a `LimeExplainer`; reuse one for many rows)."""
    return LimeExplainer(pipeline, X_background, num_samples, random_state).explain(X_row)


def shap_lime_agreement(explainer: Explainer, pipeline, X_background: pd.DataFrame, X_rows: pd.DataFrame,
                        top_k: int = 5, random_state: int = 42) -> pd.DataFrame:
    """
    Per row: how many of SHAP's top-k columns LIME also ranks in its top k, whether the two agree on the
    direction of SHAP's top-k columns, and the Spearman correlation of the two attribution vectors.
    """
    lime = LimeExplainer(pipeline, X_background, random_state=random_state)
    rows = []
    for i in range(len(X_rows)):
        X_row = X_rows.iloc[[i]]
        shap_values = merge_by_column(explainer.shap_values(X_row).iloc[0])
        lime_values = lime.explain(X_row).reindex(shap_values.index, fill_value=0.0)
        top_shap = shap_values.abs().nlargest(top_k).index
        top_lime = lime_values.abs().nlargest(top_k).index
        rows.append({
            "row": X_rows.index[i],
            f"top{top_k}_overlap": len(top_shap.intersection(top_lime)) / top_k,
            "same_direction": float(np.mean(np.sign(shap_values[top_shap]) == np.sign(lime_values[top_shap]))),
            "spearman": spearmanr(shap_values, lime_values).statistic,
        })
    return pd.DataFrame(rows).set_index("row")


# ----- Checks of the commercial layer ----- #

def calibration_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Equal-width probability bins: rows, mean predicted P(return) and observed return rate per bin."""
    y_true, proba = np.asarray(y_true, dtype=float), np.asarray(proba, dtype=float)
    bins = np.minimum((proba * n_bins).astype(int), n_bins - 1)
    table = (pd.DataFrame({"bin": bins, "predicted": proba, "observed": y_true})
             .groupby("bin").agg(rows=("observed", "size"), mean_predicted=("predicted", "mean"),
                                 observed_rate=("observed", "mean")))
    table.index = [f"{b / n_bins:.1f}-{(b + 1) / n_bins:.1f}" for b in table.index]
    return table


def interval_coverage(y_true, low, high, n_groups: int = 5) -> pd.DataFrame:
    """
    Share of actual values inside, below and above [low, high], for all rows and per group of actual value
    (quintiles by default: large accounts are where the range is most likely to miss).
    """
    frame = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "low": np.asarray(low, dtype=float),
                          "high": np.asarray(high, dtype=float)})
    frame["inside"] = frame["y"].between(frame["low"], frame["high"])
    frame["below"] = frame["y"] < frame["low"]
    frame["above"] = frame["y"] > frame["high"]
    frame["group"] = pd.qcut(frame["y"].rank(method="first"), n_groups, labels=[f"Q{i}" for i in range(1, n_groups + 1)])

    def summary(part: pd.DataFrame) -> pd.Series:
        """Share of purchases inside, below and above the range, and their median spend."""
        return pd.Series({"rows": len(part), "inside": part["inside"].mean(), "below": part["below"].mean(),
                          "above": part["above"].mean(), "actual_median": part["y"].median()})

    groups = {"All": summary(frame)} | {str(g): summary(part) for g, part in frame.groupby("group", observed=True)}
    return pd.DataFrame(groups).T


def segment_backtest(scored: pd.DataFrame, y_clf, y_reg) -> pd.DataFrame:
    """
    Per segment of the client interface: rows, mean predicted P(return) and spend, then what actually
    happened: the return rate and, among those who returned with a known spend, the mean and median spend.
    `scored` = Client.score output; y_clf / y_reg in the same row order.
    """
    frame = scored[["segment", "probability", "spend_if_return"]].copy()
    frame["returned"] = np.asarray(y_clf, dtype=float)
    frame["actual_spend"] = np.where(frame["returned"].eq(1), np.asarray(y_reg, dtype=float), np.nan)
    return frame.groupby("segment").agg(
        rows=("returned", "size"),
        predicted_return=("probability", "mean"),
        actual_return=("returned", "mean"),
        predicted_spend=("spend_if_return", "mean"),
        actual_spend_mean=("actual_spend", "mean"),
        actual_spend_median=("actual_spend", "median"),
    )


def threshold_sweep(y_true, proba, spend, settings: dict, thresholds=None) -> pd.DataFrame:
    """
    For each decision threshold t: the classification metrics of "will return" (P >= t), and the win-back
    campaign it implies: every customer with P < t is contacted with an incentive, worth `incentive_gain`
    under the assumptions in `settings` (the client: section of config.yaml).
    """
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2) if thresholds is None else np.asarray(thresholds)
    y_true, proba = np.asarray(y_true, dtype=int), np.asarray(proba, dtype=float)
    gain = incentive_gain(proba, spend, float(settings["margin_rate"]), float(settings["incentive_cost"]),
                          float(settings["incentive_uplift"]))
    rows = []
    for t in thresholds:
        predicted = (proba >= t).astype(int)
        contacted = predicted == 0
        rows.append({
            "threshold": float(t),
            "precision": precision_score(y_true, predicted, zero_division=0),
            "recall": recall_score(y_true, predicted, zero_division=0),
            "f1": f1_score(y_true, predicted, zero_division=0),
            "contacted": int(contacted.sum()),
            "campaign_gain": float(gain[contacted].sum()),
        })
    return pd.DataFrame(rows).set_index("threshold")


def incentive_sensitivity(proba, spend, margin_rate: float, costs, uplifts) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Over a grid of incentive cost (columns) and uplift (rows): the share of customers for whom the incentive
    pays for itself, and the total expected gain from contacting only those customers.
    """
    share, total = {}, {}
    for cost in costs:
        share[cost], total[cost] = {}, {}
        for uplift in uplifts:
            gain = incentive_gain(proba, spend, margin_rate, cost, uplift)
            share[cost][uplift] = float(np.mean(gain > 0))
            total[cost][uplift] = float(gain[gain > 0].sum())
    to_frame = lambda d: pd.DataFrame(d).rename_axis(index="uplift", columns="cost")
    return to_frame(share), to_frame(total)
