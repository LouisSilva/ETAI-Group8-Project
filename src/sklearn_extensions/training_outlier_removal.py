"""Model wrapper that removes outliers from the training rows only, with DBSCAN (EDA 2.4)."""
from typing import Self

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.utils import _safe_indexing, get_tags
from sklearn.utils.metaestimators import available_if


class TrainingOutlierRemoval(MetaEstimatorMixin, BaseEstimator):
    """
    Wraps the model and removes outliers from the rows it is TRAINED on; predictions are made for
    every row. In `fit`, the features are standardised and DBSCAN labels as noise the rows lying
    outside dense regions: `eps` is the `eps_quantile` of the distances to the `min_samples`-th
    nearest neighbour, so it adapts to the number of features. Inside the Pipeline it is fitted on
    each fold's training rows only, so the validation rows keep their outliers.
    """
    def __init__(self, estimator, eps_quantile: float = 0.95, min_samples: int = 10) -> None:
        """Stores the wrapped model and the DBSCAN settings."""
        self.estimator = estimator
        self.eps_quantile = eps_quantile
        self.min_samples = min_samples

    def fit(self, X, y, **fit_params) -> Self:
        """Finds the DBSCAN noise among the training rows and fits the model on the other rows."""
        Z = StandardScaler().fit_transform(np.asarray(X, dtype=float))
        distances = NearestNeighbors(n_neighbors=self.min_samples).fit(Z).kneighbors(Z)[0][:, -1]
        self.eps_ = float(np.quantile(distances, self.eps_quantile))
        keep = DBSCAN(eps=self.eps_, min_samples=self.min_samples).fit_predict(Z) != -1
        self.n_removed_ = int((~keep).sum())

        self.estimator_ = clone(self.estimator).fit(_safe_indexing(X, keep), _safe_indexing(y, keep), **fit_params)
        if hasattr(self.estimator_, "classes_"):
            self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        """Predictions of the wrapped model, for every row."""
        return self.estimator_.predict(X)

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        """Probabilities of the wrapped model, for every row."""
        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self):
        """Feature importances of the wrapped model."""
        return self.estimator_.feature_importances_

    def __sklearn_tags__(self):
        """Takes the tags of the wrapped model, so a classifier is still scored as one."""
        return get_tags(self.estimator)   # a classifier stays a classifier for the scorers
