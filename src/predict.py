"""
Batch prediction with saved pipelines: the same cleaning and features as in training, then the
classifier's decision and probability and, for the purchases predicted to return, the spend.
Writes the Kaggle submission and the regression predictions.
"""
from pathlib import Path
import joblib

import pandas as pd
import numpy as np

from .config import load_yaml_config
from .data import load_data, join_clients
from .cleaning import clean_dataset
from .preprocessing import split_features_target, add_features


def prepare_features(input_df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Same steps as in training, for purchases to predict: add the customer columns, clean (no row
    removal: every row needs a prediction) and add the engineered features.
    Returns (cleaned purchases, model features X). Used by batch prediction and the client interface.
    """
    clients = load_data(config["data"]["csv_paths"]["clients"])
    input_df = join_clients(input_df, clients, **config["data"]["join_clients"])
    cleaned_df = clean_dataset(input_df, config["cleaning"])
    cleaned_df = add_features(cleaned_df, config["preprocessing"])
    X, _, _ = split_features_target(cleaned_df, config)
    return cleaned_df, X


def predict(
    input_df: pd.DataFrame,
    config: dict,
    classifier,
    regressor=None,
    output_probability: bool = False,
    output_prediction: bool = True, # The default settings are to have just ID and the prediction, which is for the kaggle submission
    output_regression: bool = False
) -> pd.DataFrame:
    """Regression output includes only predicted returners. Otherwise keep all rows."""
    if not any([output_probability, output_prediction, output_regression]):
        raise ValueError("At least one output flag must be enabled.")

    if output_regression and regressor is None:
        raise ValueError("A regressor is required for regression predictions.")

    classification_target = config["tasks"]["classification"]["target"]
    regression_target = config["tasks"]["regression"]["target"]

    # Same steps as in training: add the customer columns, clean, add the engineered features
    cleaned_df, X = prepare_features(input_df, config)
    X_clf = X[classifier.feature_names_in_]

    predictions = pd.DataFrame({"ID": cleaned_df["ID"].to_numpy()})

    if output_probability:
        predictions[f"proba_{classification_target}"] = classifier.predict_proba(X_clf)[:, 1]

    # Return early if the other two options aren't enabled
    if not output_prediction and not output_regression: return predictions

    y_clf_pred = classifier.predict(X_clf).astype(int)
    if output_prediction:
        predictions[classification_target] = y_clf_pred

    if output_regression:
        returning_customers = y_clf_pred == 1

        # Only include customers predicted to return
        predictions = predictions.loc[returning_customers].reset_index(drop=True)

        predictions[regression_target] = (
            regressor.predict(X.loc[returning_customers, regressor.feature_names_in_])
            if returning_customers.any()
            else np.empty(0)
        )

    return predictions


def predict_csv(
    classifier_path: Path,
    regressor_path: Path | None = None,
    input_path: Path | None = None,
    output_path: Path | None = None,
    output_probability: bool = False,
    output_prediction: bool = True,
    output_regression: bool = False,
) -> None:
    """Loads saved models, predict a CSV, and save the requested outputs."""
    config = load_yaml_config()

    input_path = Path(input_path or config["data"]["csv_paths"]["test"])
    output_path = Path(output_path or "results/predictions.csv")

    classifier = joblib.load(classifier_path)
    regressor = joblib.load(regressor_path) if output_regression else None

    predictions = predict(
        input_df=pd.read_csv(input_path),
        config=config,
        classifier=classifier,
        regressor=regressor,
        output_probability=output_probability,
        output_prediction=output_prediction,
        output_regression=output_regression,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)

    print(f"{len(predictions)} rows predicted -> {output_path}")
