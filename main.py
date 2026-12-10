from datetime import datetime
from pathlib import Path
import argparse
import joblib

from src.config import load_yaml_config
from src.data import load_data, join_clients
from src.cleaning import clean_dataset, apply_row_removals
from src.preprocessing import split_features_target, development_test_split, add_engineered_features
from src.experiments import run_classification_experiment, run_regression_experiment
from src.reports import Scoreboard, save_report
from src.predict import predict_csv


def train_classification(is_save_model_enabled: bool, model_path: Path | None) -> None:
    config = load_yaml_config()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load and clean the dataset
    df_raw = load_data(config["data"]["csv_paths"]["train"])

    # Add the customer columns of clientes.csv to every purchase
    clients = load_data(config["data"]["csv_paths"]["clients"])
    df_raw = join_clients(df_raw, clients, **config["data"]["join_clients"])
    df_cleaned = clean_dataset(df_raw, config["cleaning"])

    # Training data only: remove the empty and duplicate rows (EDA 1.8)
    apply_row_removals(df_cleaned, config["cleaning"]["row_removals"])

    # Ratio features computed row by row (EDA 2.5)
    df_cleaned = add_engineered_features(df_cleaned, config["preprocessing"].get("engineered_features", {}))

    # Split the dataframe into features (X), and the targets (y_clf = the classification target, and y_reg = the regression target)
    preprocessing_config = config["preprocessing"]
    X, y_clf, y_reg = split_features_target(df_cleaned, preprocessing_config)

    # Create a development and test set for both the classification and regression task. 
    # Every decision uses the development set only; the test set stays locked
    X_dev, X_test, y_clf_dev, y_clf_test, y_reg_dev, y_reg_test = development_test_split(X, y_clf, y_reg, config["split"])

    preprocessing_config = {
        **config["preprocessing"],
        "numeric_features": X_dev.select_dtypes(include="number").columns.tolist(),
        "categorical_features": X_dev.select_dtypes(include=["object", "category", "string"]).columns.tolist(),
    }
    config = {**config, "preprocessing": preprocessing_config}

    # ----- Classification experiment ----- #
    experiment = run_classification_experiment(X_dev, y_clf_dev, config, run_id)

    # ----- Save report and scoreboard ----- #
    report = experiment.report
    new_scoreboard_row = report.to_scoreboard_row()

    output_cfg = config.get("output", {})
    results_dir = Path(output_cfg.get("results_dir", "results"))

    scoreboard = Scoreboard(task="classification", path=results_dir / "runs.csv")
    scoreboard.save_score(new_scoreboard_row)

    report_path = save_report(
        path=results_dir / f"run_{run_id}.txt",
        report=report,
        scoreboard=scoreboard
    )

    print(f"CV: {new_scoreboard_row['mean']:.5f} ± {new_scoreboard_row['std']:.5f}")
    print(f"Report saved to {report_path}")

    if not is_save_model_enabled: return

    # ----- Fit final classifier on all labelled train.csv observations ----- #
    model_path = Path(model_path or config["output"].get("model_path", "./models/classification.joblib"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    final_classifier = experiment.selected_pipeline
    labelled = y_clf.isin([0, 1])
    final_classifier.fit(X.loc[labelled], y_clf.loc[labelled].astype(int))

    joblib.dump(final_classifier, model_path)
    print(f"Model saved to {model_path}")


def train_regression(is_save_model_enabled: bool, model_path: Path | None) -> None:
    """
    Same steps as `train_classification`, for `spend_next_90d`: the regression is trained only on
    the purchases with a known spend (repeat purchases; EDA 2.1), with the settings of the
    `regression` section of config.yaml.
    """
    config = load_yaml_config()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load, join the customer columns, clean, remove empty rows, add engineered features
    df_raw = load_data(config["data"]["csv_paths"]["train"])
    clients = load_data(config["data"]["csv_paths"]["clients"])
    df_raw = join_clients(df_raw, clients, **config["data"]["join_clients"])
    df_cleaned = clean_dataset(df_raw, config["cleaning"])
    apply_row_removals(df_cleaned, config["cleaning"]["row_removals"])
    df_cleaned = add_engineered_features(df_cleaned, config["preprocessing"].get("engineered_features", {}))

    X, y_clf, y_reg = split_features_target(df_cleaned, config["preprocessing"])

    # Same chronological development/test split as the classification
    X_dev, X_test, y_clf_dev, y_clf_test, y_reg_dev, y_reg_test = development_test_split(X, y_clf, y_reg, config["split"])

    # Regression rows: development purchases with a known spend
    known_spend = y_reg_dev.notna()
    X_dev, y_reg_dev = X_dev.loc[known_spend], y_reg_dev.loc[known_spend].astype(float)

    preprocessing_config = {
        **config["preprocessing"],
        "numeric_features": X_dev.select_dtypes(include="number").columns.tolist(),
        "categorical_features": X_dev.select_dtypes(include=["object", "category", "string"]).columns.tolist(),
        "target_type": "continuous",   # the target encoder learns mean spends, not repeat rates
    }
    config = {**config, "preprocessing": preprocessing_config}

    # ----- Regression experiment ----- #
    experiment = run_regression_experiment(X_dev, y_reg_dev, config, run_id)

    # ----- Save report and scoreboard ----- #
    report = experiment.report
    new_scoreboard_row = report.to_scoreboard_row()

    results_dir = Path(config.get("output", {}).get("results_dir", "results"))
    scoreboard = Scoreboard(task="regression", path=results_dir / "runs.csv")
    scoreboard.save_score(new_scoreboard_row)
    report_path = save_report(path=results_dir / f"run_{run_id}.txt", report=report, scoreboard=scoreboard)

    print(f"CV: {new_scoreboard_row['mean']:.3f} ± {new_scoreboard_row['std']:.3f}")
    print(f"Report saved to {report_path}")

    if not is_save_model_enabled: return

    # ----- Fit the final regressor on every labelled purchase with a known spend ----- #
    model_path = Path(model_path or config["output"].get("regression_model_path", "./models/regression.joblib"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    final_regressor = experiment.selected_pipeline
    known = y_reg.notna()
    final_regressor.fit(X.loc[known], y_reg.loc[known].astype(float))

    joblib.dump(final_regressor, model_path)
    print(f"Model saved to {model_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ETAI Group 8 - Customer Repurchase Prediction"
    )

    commands = parser.add_subparsers(dest="command", required=True)

    # ----- Model Training Commands ----- #
    train_parser = commands.add_parser(
        "train", 
        aliases=["t"], 
        help="Train a classification or regression model and tune its pipeline"
    )
    train_tasks = train_parser.add_subparsers(dest="task", required="True")
    train_options = argparse.ArgumentParser(add_help=False)

    train_options.add_argument(
        "--no-save", "--no_save", "-n",
        dest="save",
        action="store_false",
        help="Do not save the fitted model to disk"
    )

    train_options.add_argument(
        "--out", "-o", "--model_path",
        dest="model_path",
        type=Path,
        default=None,
        help="Path to save the model; this option overrides the directory set in the YAML config"
    )

    train_tasks.add_parser(
        "classification",
        aliases=["classifier", "clf", "c"],
        parents=[train_options],
        help="Train the classification pipeline"
    ).set_defaults(func=lambda args: train_classification(
        is_save_model_enabled=args.save, 
        model_path=args.model_path))

    train_tasks.add_parser(
        "regression",
        aliases=["regressor", "reg", "r"],
        parents=[train_options],
        help="Train the regression pipeline"
    ).set_defaults(func=lambda args: train_regression(
        is_save_model_enabled=args.save, 
        model_path=args.model_path))

    # ----- predict.py Commands ----- #
    # main.py predict <path to classification.joblib> <OPTIONAL: path to regression.joblib>

    # Flags: 
    # --output_probability => if present, will append the `proba__repeat_purchase_90d` column which has the classifiers prediction probability for each observation.
    # --output_prediction => if present, will append the `repeat_purchase_90d` column which has the classifiers prediction for each observation.
    # --output_regression => if present, will append the `spend_next_90d` column which has the regressors prediction for each observation.

    # At least one of those flags must be present.
    # If the --output_regression flag is used, then the argument <OPTIONAL: path to regression.joblib> must've been used too, so raise an error if --output_regression was used but no regression joblib was given. 

    predict_parser = commands.add_parser(
        "predict",
        aliases=["p"],
        help="Predict repeat purchases and/or future spending"
    )

    predict_parser.add_argument(
        "classifier",
        type=Path,
        help="Path to the fitted classification pipeline"
    )

    predict_parser.add_argument(
        "regressor",
        nargs="?", # ? means 0 or 1 args
        type=Path,
        default=None,
        help="Optional path to the fitted regression pipeline"
    )

    predict_parser.add_argument(
        "--output_probability", "--output_proba", "-op",
        action="store_true",
        help="Include the `repeat_purchase_90d` probability"
    )

    predict_parser.add_argument(
        "--output_prediction", "--output_pred", "-oc",
        action="store_true",
        help="Include the `repeat_purchase_90d` prediction"
    )

    predict_parser.add_argument(
        "--output_regression", "--output_reg", "-or",
        action="store_true",
        help="Include the `spend_next_90d` prediction"
    )

    predict_parser.add_argument(
        "--input", "-i",
        dest="input_path",
        type=Path,
        default=None,
        help="Input CSV path (default: test.csv from config.yaml)"
    )

    predict_parser.add_argument(
        "--out", "-o",
        dest="output_path",
        type=Path,
        default=None,
        help="Output CSV path (default: results/predictions.csv)"
    )

    predict_parser.set_defaults(
        func=lambda args: predict_csv(
            classifier_path=args.classifier,
            regressor_path=args.regressor,
            input_path=args.input_path,
            output_path=args.output_path,
            output_probability=args.output_probability,
            output_prediction=args.output_prediction,
            output_regression=args.output_regression,
        )
    )

    # ----- Client Interface Commands ----- #
    # Read the project pdf guide
    # The regression model would only be ran on observations where the classification model predicted `repeat_thingybob_90d` == 1

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()