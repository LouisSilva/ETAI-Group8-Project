"""
Scoring of the pipelines: the scorers for the metrics named in config.yaml, chronological
cross-validation with out-of-fold predictions, the text summaries used in the reports, and the
single scoring of the held-out test set.
"""
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from sklearn.metrics import classification_report, confusion_matrix, fbeta_score, get_scorer, make_scorer
from sklearn.model_selection import cross_validate
from sklearn.base import clone, is_classifier


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers



def out_of_fold_values(model, X) -> NDArray[np.float64]:
    """Probability of the positive class for a classifier, prediction for a regressor."""
    if is_classifier(model):
        return model.predict_proba(X)[:, 1]
    return np.asarray(model.predict(X), dtype=float)



def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1) -> tuple[pd.DataFrame, NDArray[np.float64]]:
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof_proba):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof_proba: out-of-fold probability of the positive class for every row, from the
        fold model that did not train on it. `cv` must be a partition (each row validated
        exactly once).
    """
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scorers,
        return_train_score=True,
        return_estimator=True,
        return_indices=True,
        n_jobs=n_jobs
    )

    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof_proba = np.full(len(X), np.nan)
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        oof_proba[val_idx] = out_of_fold_values(model, X.iloc[val_idx])

    return fold_scores, oof_proba



def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"({len(fold_scores)} chronological folds, selection metric: {selection_metric}):",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)



def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """Confusion matrix and classification report of the out-of-fold predictions, as text."""
    y_pred = (oof_proba >= threshold).astype(int)
    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred),
        index=["true 0", "true 1"],
        columns=["predicted 0", "predicted 1"]
    )

    return (f"Out-of-fold predictions, development set (threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")


def holdout_scores(pipeline, X_train, y_train, X_test, y_test, scorers: dict) -> dict:
    """
    Fits a fresh copy of the selected `pipeline` on the development rows and scores it once on the
    held-out test rows, on every metric in `scorers`. No decision uses these scores: they estimate how
    the chosen pipeline does on later, unseen purchases.
    """
    model = clone(pipeline).fit(X_train, y_train)
    return {name: float(scorer(model, X_test, y_test)) for name, scorer in scorers.items()}
