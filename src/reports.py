"""
Run reports and scoreboard. Each training run writes a text report (settings, fold scores,
tuning and held-out test scores) and adds one row to the task's runs.csv, so runs can be compared.
"""
from typing import Any, ClassVar
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd

from .evaluation import cv_report, oof_classification_report
from .tuning import tuning_report


def holdout_text(scores: dict | None, rows: int | None) -> str:
    """Held-out test scores as text (neg_* metrics are shown as positive errors)."""
    if not scores:
        return "DISABLED"
    lines = [f"({rows} purchases, scored once with the pipeline fitted on the development set):", ""]
    for name, value in scores.items():
        if name.startswith("neg_"):
            lines.append(f"    {name[4:]:<30} {-value:,.3f}")
        else:
            lines.append(f"    {name:<30} {value:.3f}")
    return "\n".join(lines)


@dataclass
class BaseReport:
    """Shared results and reporting functionality for both tasks."""
    task: ClassVar[str]
    metric_note: ClassVar[str] = ""
    holdout_title: ClassVar[str] = "Held-out Test Report"

    run_id: str
    config: dict
    baseline_score: float
    untuned_scores: pd.DataFrame
    development_rows: int

    nested_scores: pd.DataFrame | None = None
    study: Any | None = None

    holdout_scores: dict | None = None
    holdout_rows: int | None = None

    total_features: int | None = None
    selected_features: list[str] | None = None
    selected_min_votes: int | None = None

    @property
    def task_cfg(self) -> dict:
        """Settings of this report's task in config.yaml."""
        return self.config["tasks"][self.task]

    @property
    def model_name(self) -> str:
        """Name of the selected model."""
        return self.task_cfg["models"]["selected_model"]

    @property
    def final_scores(self) -> pd.DataFrame:
        """Fold scores of the nested CV when tuning ran, otherwise of the untuned CV."""
        return (
            self.nested_scores
            if self.nested_scores is not None
            else self.untuned_scores
        )

    def settings(self) -> dict:
        """Model and preprocessing settings shared by the report and scoreboard."""
        prep = self.config["preprocessing"]
        models = self.task_cfg["models"]
        anomaly = self.task_cfg.get("anomaly", {})

        anomaly_method = (
            anomaly.get("method", "off")
            if anomaly.get("enabled")
            else "off"
        )

        if anomaly_method == "lof":
            anomaly_method = f"lof(n_neighbours={anomaly.get('n_neighbours', 20)})"

        return {
            "model": self.model_name,
            "params": str(models.get(models["selected_model"], {})),
            "encoder": prep["encoder"],
            "scaler": prep["scaler"],
            "numerical_imputer": prep["numeric_imputation"].get(
                "selected_imputer", "simple_imputer"
            ),
            "categorical_imputer": prep["categorical_imputation"].get(
                "selected_imputer", "simple_imputer"
            ),
            "anomaly": anomaly_method,
            "feature_selection": (
                f"min_votes {self.selected_min_votes}"
                if self.selected_min_votes is not None
                else "off"
            ),
        }

    def to_scoreboard_row(self) -> dict:
        """Structured results for runs.csv."""

        scores = self.final_scores["validation"]

        return {
            "run_id": self.run_id,
            "task": self.task,
            "data": self.config["data"]["csv_paths"]["train"],

            **self.settings(),

            "tuned": self.study is not None,
            "tuned_params": (
                str(self.study.best_params)
                if self.study is not None
                else ""
            ),

            "metric": self.task_cfg["selection_metric"],
            "mean": scores.mean(),
            "std": scores.std(ddof=1),
            "untuned": self.untuned_scores["validation"].mean(),
            "floor": self.baseline_score,

            **{
                f"fold_{i}": score
                for i, score in enumerate(scores, start=1)
            },

            **{
                f"test_{name}": value
                for name, value in (self.holdout_scores or {}).items()
            },
        }

    def extra_sections(self) -> list[str]:
        """Additional report sections specific to a task."""
        return []

    def __str__(self) -> str:
        """The full text report: settings, floor, untuned and nested CV, tuning and held-out test scores."""
        cfg = self.task_cfg
        cv = self.config["cv"]
        settings = self.settings()

        metrics = cfg["metrics"]
        metric = cfg["selection_metric"]

        tuning = (
            f"Optuna, {len(self.study.trials)} trials"
            if self.study is not None
            else "off"
        )

        header = dedent(f"""
Run ID: {self.run_id}
Task: {self.task.capitalize()} ({cfg["target"]})
Development rows: {self.development_rows}

Model: {settings["model"]}
Default hyperparameters: {settings["params"]}

Preprocessing:
    - Encoder: {settings["encoder"]}
    - Scaler: {settings["scaler"]}
    - Numeric imputer: {settings["numerical_imputer"]}
    - Categorical imputer: {settings["categorical_imputer"]}

Cross-validation:
    - Outer folds: {cv["outer_splits"]}
    - Inner folds: {cv["inner_splits"]}
    - Validation window: {cv["validation_length_days"]} days
    - Prediction horizon: {cv["horizon_length_days"]} days
    - Metrics: {metrics}{self.metric_note}
    - Selection metric: {metric}

Anomaly detection: {settings["anomaly"]}
Feature selection: {settings["feature_selection"]}
Hyperparameter tuning: {tuning}
""").strip()

        nested = (
            cv_report(self.nested_scores, metrics, metric)
            if self.nested_scores is not None
            else "DISABLED"
        )

        tuned = (
            tuning_report(self.study, self.nested_scores, metric)
            if self.study is not None and self.nested_scores is not None
            else "DISABLED"
        )

        kept = "All"

        if self.selected_features is not None:
            kept = f"{len(self.selected_features)} of {self.total_features}\n"
            kept += ", ".join(self.selected_features)

        sections = [
            header,

            f"Untuned Chronological CV Report "
            f"{cv_report(self.untuned_scores, metrics, metric)}\n\n"
            f"Dummy model floor: {metric} = {self.baseline_score:.3f}",

            f"Nested Chronological CV Report {nested}",

            f"Hyperparameter Tuning Report\n{tuned}",

            f"Features kept: {kept}",

            *self.extra_sections(),

            f"{self.holdout_title} "
            f"{holdout_text(self.holdout_scores, self.holdout_rows)}",
        ]

        separator = "\n\n" + "=" * 60 + "\n\n"
        return separator.join(sections)


@dataclass
class ClassificationReport(BaseReport):
    """Results specific to classification experiments."""
    task = "classification"

    oof_true: pd.Series | None = None
    oof_proba: np.ndarray | None = None

    def extra_sections(self) -> list[str]:
        """Adds the out-of-fold classification report."""
        text = "DISABLED"

        if self.oof_true is not None and self.oof_proba is not None:
            text = oof_classification_report(
                self.oof_true,
                self.oof_proba,
            )

        return [f"Out-of-Fold Classification Report\n{text}"]


@dataclass
class RegressionReport(BaseReport):
    """Results specific to regression experiments."""
    task = "regression"

    metric_note = " (neg_* errors are negated, closer to zero is better)"
    holdout_title = "Held-out Test Report for actual returners with known spend"

    @property
    def model_name(self) -> str:
        """Name of the selected model, with "(log target)" when the spend is modelled on a log scale."""
        name = super().model_name

        if self.task_cfg["models"].get("log_target"):
            return f"{name} (log target)"

        return name


class Scoreboard:
    """Comparison of classification or regression runs."""
    runs: pd.DataFrame
    task: str

    def __init__(self, task: str, path: str | Path = "./results/runs.csv") -> None:
        """Scoreboard of one task, read from its runs.csv."""
        self.task = task
        self.path = Path(path)

        self.load_runs_from_path()

    def load_runs_from_path(self) -> None:
        """
        Tries to load previous runs from the CSV located at `self.path` into a DataFrame.
        It will create an empty DataFrame if the CSV doesn't exist."""
        self.runs = (
            pd.read_csv(self.path, dtype={"run_id": str})
            if self.path.exists()
            else pd.DataFrame()
        )

    def save_score(self, new_scoreboard_row: dict) -> None:
        """Appends one run (`new_scoreboard_row`) to the CSV at `self.path` (created if needed)."""
        self.runs = pd.concat([self.runs, pd.DataFrame([new_scoreboard_row])], ignore_index=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.runs.to_csv(self.path, index=False)

    @property
    def table(self) -> pd.DataFrame:
        """Returns the sorted `runs` DataFrame of runs with task = `self.task`."""
        if self.runs.empty:
            return pd.DataFrame()

        matching = self.runs.loc[self.runs["task"].eq(self.task)]
        columns = [
            "run_id",
            "model",
            "tuned",
            "encoder",
            "scaler",
            "numerical_imputer",
            "anomaly",
            "feature_selection",
            "mean",
            "std",
        ]

        return matching.sort_values("mean", ascending=False)[columns]

    def __str__(self) -> str:
        """The scoreboard as a text table."""
        if self.table.empty:
            return "No comparable runs."

        return self.table.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )



def save_report(
    path: str | Path,
    report: BaseReport,
    scoreboard: Scoreboard | None = None
) -> Path:
    """Write the report's text representation and optionally, the scoreboard. Returns the path where the report was written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sections = [str(report)]
    if scoreboard is not None:
        sections.append(f"Scoreboard:\n {str(scoreboard)}")

    path.write_text("\n\n".join(sections), encoding="utf-8")

    return path
