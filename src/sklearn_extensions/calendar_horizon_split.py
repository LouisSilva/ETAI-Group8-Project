"""Chronological cross-validation split by calendar days, with a gap for the 90-day target (EDA 2.1)."""
from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd

from sklearn.model_selection import BaseCrossValidator


class CalendarHorizonSplit(BaseCrossValidator):
    """
    Like TimeSeriesSplit, but the folds are cut by calendar days instead of row positions. Working back
    from the last date, each validation block covers `validation_length_days`, and the training rows
    end `horizon_length_days` before it, so no training label overlaps the validation period.
    """
    def __init__(
        self,
        date_column: str,
        horizon_length_days: int,
        validation_length_days: int,
        n_splits: int = 5,
    ) -> None:
        """Stores the lengths as day spans."""
        self.date_column = date_column
        self.horizon_length = pd.Timedelta(days=horizon_length_days)
        self.validation_length = pd.Timedelta(days=validation_length_days)
        self.n_splits = n_splits

    def split(
        self,
        X: pd.DataFrame,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
    ) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Yields (train indices, validation indices) for each fold, oldest validation block first."""
        if self.date_column not in X.columns:
            raise KeyError(f"The date column '{self.date_column}' does not exist.")

        dates = pd.to_datetime(X[self.date_column])
        if dates.isna().any():
            raise ValueError(f"The date column '{self.date_column}' contains {X[self.date_column].isna().sum()} missing values.")

        end_date = dates.max().normalize() + pd.Timedelta(days=1)   # the day after the last purchase

        for i in range(self.n_splits):
            validation_start_date = end_date - self.validation_length * (self.n_splits - i)
            validation_end_date = validation_start_date + self.validation_length

            # A training row's 90-day label must be known before the validation block starts
            train_mask = dates + self.horizon_length < validation_start_date
            validation_mask = (dates >= validation_start_date) & (dates < validation_end_date)

            train_idx = np.flatnonzero(train_mask)
            validation_idx = np.flatnonzero(validation_mask)

            if len(train_idx) == 0 or len(validation_idx) == 0:
                raise ValueError(f"Empty fold {i + 1}")

            yield train_idx, validation_idx

    def get_n_splits(
        self,
        X: pd.DataFrame | None = None,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
    ) -> int:
        """Number of folds."""
        return self.n_splits
