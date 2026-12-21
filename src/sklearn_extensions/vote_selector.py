"""Feature selection by vote of three models, fitted inside each training fold (EDA 2.8)."""
from typing import Self

import numpy as np

from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.preprocessing import StandardScaler


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models, fitted on the training rows
    only: a random forest and gradient boosting vote for the features with above-average importance,
    and an L1 model (logistic regression for classification, Lasso for regression) for the features
    it does not shrink to zero.
    """
    def __init__(
        self,
        min_votes: int = 2,
        lasso_C: float = 0.01,
        lasso_alpha: float = 0.01,
        random_state: int | None = None,
        task: str = "classification",
    ) -> None:
        """Stores the settings; the voters are fitted in `fit`."""
        self.min_votes = min_votes
        self.lasso_C = lasso_C
        self.lasso_alpha = lasso_alpha
        self.random_state = random_state
        self.task = task

    def __setstate__(self, state):
        """Pipelines saved before the regression option load as classification selectors."""
        state.setdefault("task", "classification")
        state.setdefault("lasso_alpha", 0.01)
        super().__setstate__(state)

    def fit(self, X, y) -> Self:
        """Fits the three voters and stores the votes per feature (`votes_`) and the kept features (`support_`)."""
        if self.task == "classification":
            Forest = RandomForestClassifier
            Booster = GradientBoostingClassifier

            linear = LogisticRegression(
                l1_ratio=1.0,
                C=self.lasso_C,
                solver="liblinear",
                random_state=self.random_state,
            ).fit(X, y)

        elif self.task == "regression":
            Forest = RandomForestRegressor
            Booster = GradientBoostingRegressor

            X_scaled = StandardScaler(with_mean=False).fit_transform(X)
            y_scaled = StandardScaler().fit_transform(
                np.asarray(y).reshape(-1, 1)
            ).ravel()

            linear = Lasso(
                alpha=self.lasso_alpha,
                max_iter=10000
            ).fit(X_scaled, y_scaled)

        else:
            raise ValueError(f"Unknown task: {self.task}")

        forest = Forest(
            n_estimators=200,
            min_samples_leaf=20,
            random_state=self.random_state,
            n_jobs=1
        ).fit(X, y)

        booster = Booster(random_state=self.random_state).fit(X, y)

        self.votes_ = np.sum([
            forest.feature_importances_ > forest.feature_importances_.mean(),
            booster.feature_importances_ > booster.feature_importances_.mean(),
            np.abs(linear.coef_.ravel()) > 1e-8,
        ], axis=0)

        self.support_ = self.votes_ >= self.min_votes

        # No feature reaches min_votes: keep the most-voted ones rather than none
        if not self.support_.any():
            self.support_ = self.votes_ == self.votes_.max()

        return self

    def _get_support_mask(self):
        """Mask of the kept features, used by `transform`."""
        return self.support_
