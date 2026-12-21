"""
Command-line entry point of the project. Every task runs from here, without changing code:

- `train classification` / `train regression`: from raw data to a saved model, with the report of
  the cross-validation, the Optuna search and the held-out test scores;
- `predict`: batch predictions for a CSV (the Kaggle submission and the spend predictions);
- `client`: the client interface for one purchase, or a call list for a whole CSV;
- `app`: the same client interface as a web app.

All settings come from config.yaml; the README lists every command.
"""
from datetime import datetime
from pathlib import Path
import argparse
import json
import joblib
import numpy as np

from src.config import load_yaml_config
from src.data import load_data, join_clients
from src.cleaning import clean_dataset, apply_row_removals
from src.preprocessing import split_features_target, development_test_split, add_features
from src.experiments import run_classification_experiment, run_regression_experiment
from src.reports import Scoreboard, save_report
from src.predict import predict_csv
from src.evaluation import build_scorers, holdout_scores


def train_classification(is_save_model_enabled: bool, model_path: Path | None) -> None:
    """
    Trains the classifier from the raw data: join, cleaning, row removals and engineered features,
    then the experiment (floor, untuned and nested CV, Optuna search) on the development purchases.
    The selected pipeline is scored once on the held-out test set, the report and scoreboard are
    saved, and the final pipeline is refitted on every labelled purchase and saved.
    """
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

    # Ratio features (EDA 2.5) and calendar features (EDA 2.1), computed row by row
    df_cleaned = add_features(df_cleaned, config["preprocessing"])

    # Features and the two targets
    preprocessing_config = config["preprocessing"]
    X, y_clf, y_reg = split_features_target(df_cleaned, config)

    # Development and held-out test sets, shared by both tasks.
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

    # ----- Held-out test set: the selected pipeline is scored once, no decision uses it ----- #
    report = experiment.report
    report.holdout_scores = holdout_scores(
        experiment.selected_pipeline, X_dev, y_clf_dev, X_test, y_clf_test.astype(int),
        build_scorers(config["tasks"]["classification"]["metrics"]),
    )
    report.holdout_rows = len(X_test)

    # ----- Save report and scoreboard ----- #
    new_scoreboard_row = report.to_scoreboard_row()

    output_cfg = config["tasks"]["classification"]["output"]
    results_dir = Path(output_cfg["results_dir"])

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
    model_path = Path(model_path or output_cfg["model_path"])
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
    df_cleaned = add_features(df_cleaned, config["preprocessing"])

    X, y_clf, y_reg = split_features_target(df_cleaned, config)

    # Same chronological development/test split as the classification
    X_dev, X_test, y_clf_dev, y_clf_test, y_reg_dev, y_reg_test = development_test_split(X, y_clf, y_reg, config["split"])

    # Regression rows: development purchases with a known spend
    known_spend = y_clf_dev.eq(1) & y_reg_dev.notna()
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

    # ----- Held-out test set: customers who actually returned, scored once ----- #
    report = experiment.report
    returned = y_clf_test.eq(1) & y_reg_test.notna()
    report.holdout_scores = holdout_scores(
        experiment.selected_pipeline, X_dev, y_reg_dev, X_test.loc[returned], y_reg_test.loc[returned].astype(float),
        build_scorers(config["tasks"]["regression"]["metrics"]),
    )
    report.holdout_rows = int(returned.sum())

    # ----- Save report and scoreboard ----- #
    new_scoreboard_row = report.to_scoreboard_row()
    output_cfg = config["tasks"]["regression"]["output"]

    results_dir = Path(output_cfg["results_dir"])
    scoreboard = Scoreboard(task="regression", path=results_dir / "runs.csv")
    scoreboard.save_score(new_scoreboard_row)
    report_path = save_report(path=results_dir / f"run_{run_id}.txt", report=report, scoreboard=scoreboard)

    print(f"CV: {new_scoreboard_row['mean']:.3f} ± {new_scoreboard_row['std']:.3f}")
    print(f"Report saved to {report_path}")

    if not is_save_model_enabled: return

    # ----- Fit the final regressor on every labelled purchase with a known spend ----- #
    model_path = Path(model_path or output_cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    final_regressor = experiment.selected_pipeline
    known = y_clf.eq(1) & y_reg.notna()   # every labelled purchase, test period included
    final_regressor.fit(X.loc[known], y_reg.loc[known].astype(float))

    joblib.dump(final_regressor, model_path)
    print(f"Model saved to {model_path}")

    # Spend range for the client interface: how far the CV predictions fell from the true spend, as
    # ratios of (1 + spend). Out-of-fold, so the range reflects errors on purchases the model did not see.
    oof = experiment.oof_predictions
    valid = np.isfinite(oof) & (oof > -1)
    log_errors = np.log1p(y_reg_dev.to_numpy()[valid]) - np.log1p(oof[valid])
    low_q, high_q = config["client"]["spend_range_quantiles"]
    interval = {
        "quantiles": [low_q, high_q],
        "log_error": [float(np.quantile(log_errors, low_q)), float(np.quantile(log_errors, high_q))],
        "oof_rows": int(valid.sum()),
        "run_id": run_id,
    }
    interval_path = Path(output_cfg["spend_range_path"])
    interval_path.write_text(json.dumps(interval, indent=2))
    print(f"Spend range saved to {interval_path}")


# Optional basket flags of the client command: (flag, column, type)
BASKET_FLAGS = [
    ("--gross", "gross_total", float), ("--net", "net_total", float), ("--tax", "total_tax", float),
    ("--shipping", "total_shipping", float), ("--line-discount", "total_line_item_discount", float),
    ("--global-discount", "total_global_discount", float), ("--cost", "cost", float),
    ("--details", "details_count", int), ("--invoices", "invoice_count_current_purchase", int),
    ("--payment-type", "payment_type", str), ("--salesperson", "salesperson", str),
    ("--zone", "commercial_zone", str), ("--transport", "transport_method", str),
    ("--warehouse", "warehouse", str), ("--series", "document_series", str),
]


def _parse_value(text: str):
    """'10' -> 10.0, 'abc' -> 'abc' (values given with --set)."""
    try:
        return float(text)
    except ValueError:
        return text


def run_client(args) -> None:
    """The client interface in the terminal: one purchase, or a CSV of purchases as a call list."""
    import pandas as pd
    from src.client import Client, ModelsNotFoundError, format_result

    config = load_yaml_config()
    try:
        client = Client(config)
    except ModelsNotFoundError as error:
        raise SystemExit(str(error))

    if args.batch:
        call_list = client.call_list(pd.read_csv(args.batch), explain=args.explain)
        out = Path(args.out or config["client"]["call_list_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        call_list.to_csv(out, index=False)
        print(f"{len(call_list)} purchases scored -> {out}")
        print(call_list["segment"].value_counts().rename("purchases").to_string())
        return

    request = json.loads(args.input.read_text()) if args.input else {}
    customer_id = args.customer if args.customer is not None else (None if args.new else request.get("customer_id"))
    purchase_date = args.date or request.get("purchase_date") or datetime.now().strftime("%Y-%m-%d")
    basket = dict(request.get("basket", {}))
    if args.payable is not None:
        basket["total_amount_payable"] = args.payable
    for _, column, _ in BASKET_FLAGS:
        if getattr(args, column) is not None:
            basket[column] = getattr(args, column)
    if "total_amount_payable" not in basket:
        raise SystemExit("Give the purchase amount with --payable (or total_amount_payable in the JSON basket).")

    overrides = dict(request.get("overrides", {}))
    for item in args.set:
        column, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects COLUMN=VALUE, got {item!r}")
        overrides[column.strip()] = _parse_value(value.strip())

    try:
        result = client.score_purchase(purchase_date, basket, customer_id, overrides, explain=args.explain)
    except ValueError as error:
        raise SystemExit(str(error))
    print(format_result(result))


def run_app(args) -> None:
    """Starts the Streamlit app (app/streamlit_app.py)."""
    import subprocess
    import sys
    root = Path(__file__).resolve().parent      # .streamlit/config.toml is read from here
    print("Starting the app; it opens in your browser. Press Ctrl+C here to stop it.")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(root / "app" / "streamlit_app.py")], cwd=root, check=False)


def main() -> None:
    """Command-line entry point: train, predict, client and app (every command is in the README)."""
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

    # ----- Predict command ----- #
    # At least one --output_* flag is needed; --output_regression also needs the regressor path.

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
    client_parser = commands.add_parser(
        "client",
        aliases=["c"],
        help="Score one new purchase (returning or new customer), or a CSV of purchases as a call list",
        description="Examples:\n"
                    "  python main.py client --customer 519184 --payable 286.37\n"
                    "  python main.py client --new --payable 500 --date 2026-12-14\n"
                    "  python main.py client --input examples/returning_customer.json\n"
                    "  python main.py client --customer 519184 --payable 286.37 --set days_since_previous_purchase=10\n"
                    "  python main.py client --batch data/test.csv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    who = client_parser.add_mutually_exclusive_group()
    who.add_argument("--customer", "-c", type=int, help="customer_id of a returning customer (history read from train.csv)")
    who.add_argument("--new", action="store_true", help="A new customer with no purchase history")
    client_parser.add_argument("--date", "-d", default=None, help="Purchase date, YYYY-MM-DD (default: today)")
    client_parser.add_argument("--payable", "-p", type=float, help="Total amount payable of the purchase (EUR)")

    for flag, column, kind in BASKET_FLAGS:
        client_parser.add_argument(flag, dest=column, type=kind, default=None, help=f"Basket: {column}")

    client_parser.add_argument("--input", "-i", type=Path, help="JSON file with customer_id, purchase_date, basket and overrides")
    client_parser.add_argument("--set", "-s", action="append", default=[], metavar="COLUMN=VALUE",
                               help="Override any column, history included (repeatable): what-if analysis")
    client_parser.add_argument("--batch", "-b", type=Path, help="Score every purchase of a CSV (test.csv schema) into a call list")
    client_parser.add_argument("--out", "-o", type=Path, default=None, help="Call list output path (default: from config.yaml)")
    client_parser.add_argument("--no-explain", dest="explain", action="store_false", help="Skip the SHAP reasons (faster)")
    client_parser.set_defaults(func=run_client)

    app_parser = commands.add_parser("app", help="Open the client interface as a web app (Streamlit)")
    app_parser.set_defaults(func=run_app)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
