"""
Everything between the clean data and the model input:

- the split into features and targets, and the chronological development / test split;
- the features added row by row before modelling (ratio features and calendar features);
- the preprocessing step of the pipeline (scaling, imputation and encoding), fitted inside each
  training fold.
"""
import math
from typing import Any
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler, MinMaxScaler, RobustScaler

from .sklearn_extensions import NamedCountEncoder


def split_features_target(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Takes the DataFrame as input and splits it into the feature set (X), and the target sets for the classification and regression problem.

    Returns (X, y_classification, y_regression)
    """
    classification_target = config["tasks"]["classification"]["target"]
    regression_target = config["tasks"]["regression"]["target"]

    drop_columns = set(config["preprocessing"].get("drop_columns", []))
    drop_columns.update([classification_target, regression_target])

    X = df.drop(columns=list(drop_columns), errors="ignore").copy()
    y_classification = df.get(classification_target)
    y_regression = df.get(regression_target)

    return X, y_classification, y_regression


def development_test_split(
    X: pd.DataFrame,
    y_classification: pd.Series,
    y_regression: pd.Series,
    split_config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Returns (X_dev, X_test, y_clf_dev, y_clf_test, y_reg_dev, y_reg_test),
    where clf = classification, and reg = regression.
    """
    dates = X["purchase_date"]
    horizon_length = pd.Timedelta(days=split_config["horizon_length_days"])
    test_size = split_config["test_size"]

    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1. Currently, it is set to {test_size}.")

    # Keep observations with valid classification labels and dates
    eligible = y_classification.isin([0, 1]) & dates.notna()
    eligible_dates = dates.loc[eligible].sort_values(ascending=True)

    if len(eligible_dates) < 2:
        raise ValueError("Not enough eligible observations to split")

    # Number of observations to use for the test set
    n_test = math.ceil(len(eligible_dates) * test_size)

    # First date of the test period
    test_start_date = eligible_dates.iloc[-n_test].normalize()

    dev_mask = eligible & (dates + horizon_length < test_start_date)
    test_mask = eligible & (dates >= test_start_date)

    return (
        X.loc[dev_mask].copy(),
        X.loc[test_mask].copy(),
        y_classification.loc[dev_mask].copy(),
        y_classification.loc[test_mask].copy(),
        y_regression.loc[dev_mask].copy(),
        y_regression.loc[test_mask].copy(),
    )


_SCALERS: dict[str, Any] = {
    "none": "passthrough",
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler
}

def _onehot_name(column, category) -> str:
    """'warehouse=A': the separator lets src/explain.py find the column a one-hot feature comes from."""
    return f"{column}={category}"


_ENCODERS: dict[str, Any] = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False, feature_name_combiner=_onehot_name),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: NamedCountEncoder(handle_unknown=0, handle_missing=0),
    # Cross-fitting folds: stratified for a binary target, plain for a continuous one (regression)
    "target": lambda seed, target_type="binary": TargetEncoder(
        target_type=target_type,
        cv=(StratifiedKFold if target_type == "binary" else KFold)(5, shuffle=True, random_state=seed),
    ),
}

# Numeric imputers. "iterative" is MICE with one completed dataset; "random_forest" is the
# missForest idea (each column predicted from the others by a random forest). Both learn only
# from the feature columns, never from the target, so they also run on data to predict.
_NUMERIC_IMPUTERS: dict[str, Any] = {
    "simple_imputer": lambda cfg, seed: SimpleImputer(
        strategy=cfg.get("strategy", "median"),
        add_indicator=cfg.get("add_indicator", False)
    ),

    "knn": lambda cfg, seed: KNNImputer(
        n_neighbors=cfg.get("n_neighbors", 5),
        add_indicator=cfg.get("add_indicator", False)
    ),

    "iterative": lambda cfg, seed: IterativeImputer(
        max_iter=cfg.get("max_iter", 10),
        add_indicator=cfg.get("add_indicator", False),
        random_state=seed
    ),

    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=cfg.get("n_estimators", 50),
            min_samples_leaf=cfg.get("min_samples_leaf", 5),
            random_state=seed,
            n_jobs=cfg.get("n_jobs", 1)),
        max_iter=cfg.get("max_iter", 10),
        n_nearest_features=cfg.get("n_nearest_features", None),
        add_indicator=cfg.get("add_indicator", False),
        random_state=seed
    ),
}

_CATEGORICAL_IMPUTERS: dict[str, Any] = {
    "simple_imputer": lambda cfg, seed: SimpleImputer(
        strategy=cfg.get("strategy", "most_frequent"),
        add_indicator=cfg.get("add_indicator", False)
    ),
}


def add_engineered_features(df: pd.DataFrame, features: dict) -> pd.DataFrame:
    """
    Returns a copy of `df` with one new column per entry of `features` ({name: formula}), each a pandas
    `eval` expression on the numeric columns of the same row (EDA 2.5). Divisions by zero give NaN,
    imputed later like any missing value. Row by row, so there is no leakage.
    """
    numeric = df.select_dtypes("number").astype(float)
    out = df.copy()
    for name, formula in features.items():
        out[name] = numeric.eval(formula, engine="python").replace([np.inf, -np.inf], np.nan)
    return out


CALENDAR_FEATURES = ("month_sin", "month_cos", "spike_month", "days_to_next_spike")


def add_calendar_features(df: pd.DataFrame, calendar_config: dict, date_column: str = "purchase_date") -> pd.DataFrame:
    """
    Returns a copy of `df` with the calendar features listed in `calendar_config["features"]`, computed
    from the purchase date only, so they are known at the time of the purchase (EDA 2.1, Seasonality):
      - month_sin, month_cos: the month as a point on a circle, so December and January are neighbours;
      - spike_month: 1 in the months of the volume peaks (`spike_months`), 0 otherwise;
      - days_to_next_spike: days from the purchase to the first day of the next peak month (0 on that day).
    Dates are anonymised with their intervals preserved: the cycle is real, the month names may not be.
    Returns `df` unchanged when `enabled` is false.
    """
    if not calendar_config or not calendar_config.get("enabled", False):
        return df
    unknown = set(calendar_config["features"]) - set(CALENDAR_FEATURES)
    if unknown:
        raise ValueError(f"Unknown calendar features {sorted(unknown)}; options: {list(CALENDAR_FEATURES)}")

    out = df.copy()
    dates = pd.to_datetime(out[date_column])
    month = dates.dt.month
    cycle = calendar_config.get("cycle_months", 12)
    spikes = sorted(calendar_config.get("spike_months", []))
    wanted = calendar_config["features"]

    if "month_sin" in wanted:
        out["month_sin"] = np.sin(2 * np.pi * (month - 1) / cycle)
    if "month_cos" in wanted:
        out["month_cos"] = np.cos(2 * np.pi * (month - 1) / cycle)
    if "spike_month" in wanted:
        out["spike_month"] = month.isin(spikes).astype(float).where(dates.notna())
    if "days_to_next_spike" in wanted:
        def days_to_next(date):
            """Days from the purchase to the first day of the next peak month (0 on that day)."""
            if pd.isna(date):
                return np.nan
            starts = [pd.Timestamp(date.year + y, m, 1) for y in (0, 1) for m in spikes]
            return min((s - date.normalize()).days for s in starts if s >= date.normalize())
        out["days_to_next_spike"] = dates.map(days_to_next).astype(float)
    return out


def add_features(df: pd.DataFrame, preprocessing_config: dict) -> pd.DataFrame:
    """
    Every feature added before modelling: the row-wise ratios (EDA 2.5) and the calendar features
    (EDA 2.1). Used by training, batch prediction and the client interface alike, so all get the same features.
    """
    out = add_engineered_features(df, preprocessing_config.get("engineered_features", {}))
    return add_calendar_features(out, preprocessing_config.get("calendar_features", {}))


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Builds the unfitted ColumnTransformer described by `preprocessing_config`: scaling and
    imputation for numeric columns (scaled first, so distance-based imputers compare columns
    on one scale; scalers ignore NaN when fitting), imputation and encoding for categorical
    columns, and the missingness flags passed through. Every encoder tolerates unseen categories.
    """
    random_state = preprocessing_config.get("random_state")

    scaler_factory = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    encoder_name = preprocessing_config["encoder"]
    if encoder_name == "target":   # "binary" for classification, "continuous" for regression
        encoder = _ENCODERS["target"](random_state, preprocessing_config.get("target_type", "binary"))
    else:
        encoder = _ENCODERS[encoder_name](random_state)

    selected_numeric_imputer = preprocessing_config["numeric_imputation"].get("selected_imputer", "simple_imputer")
    if selected_numeric_imputer not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric imputer: {selected_numeric_imputer}. Options: {list(_NUMERIC_IMPUTERS)}")

    numeric_pipeline = Pipeline([
        ("scale", scaler),
        ("impute", _NUMERIC_IMPUTERS[selected_numeric_imputer](preprocessing_config["numeric_imputation"].get(selected_numeric_imputer, {}), random_state)),
    ])

    selected_categorical_imputer = preprocessing_config["categorical_imputation"].get("selected_imputer", "simple_imputer")
    if selected_categorical_imputer not in _CATEGORICAL_IMPUTERS:
        raise ValueError(f"Unknown categorical imputer: {selected_categorical_imputer}. Options: {list(_CATEGORICAL_IMPUTERS)}")

    categorical_pipeline = Pipeline([
        ("impute", _CATEGORICAL_IMPUTERS[selected_categorical_imputer](preprocessing_config["categorical_imputation"].get(selected_categorical_imputer, {}), random_state)),
        ("encode", encoder),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
        ("categorical", categorical_pipeline, preprocessing_config["categorical_features"]),
    ])
