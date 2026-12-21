"""
Hyperparameter tuning with Optuna, and nested cross-validation.

Optuna searches the preprocessing options, the model and its hyperparameters together. It uses the
development set only, and scores every candidate by cross-validation of the
whole pipeline on the same folds, on the selection metric. The best trial's score is the
maximum of many noisy scores, so it is optimistic; the honest estimate of "tune, then refit"
comes from `nested_cross_validate`.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
import optuna

from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from .evaluation import out_of_fold_values
from .model import build_task_pipeline


class PipelineSearch:
    """
    What Optuna searches for one task: preprocessing options, model choice and hyperparameters at once.

    Each trial first draws the pipeline options listed in the task's `tuning -> options` (config paths
    such as `preprocessing.scaler` or `tasks.classification.models.selected_model`, each with its
    choices), writes them into a copy of the config and builds the pipeline from it. It then draws the
    hyperparameters of the model that was chosen (`tuning -> search_spaces -> <model>`), plus
    `feature_selection -> search_spaces` when selection is on. With no options listed, this is the
    usual hyperparameter search of the model set in config.yaml.
    """
    def __init__(self, config: dict, task: str, memory=None) -> None:
        """Stores the config, the task and the pipeline cache."""
        self.config = config
        self.task = task
        self.memory = memory

    def sample(self, trial) -> tuple[dict, Pipeline]:
        """Draws one candidate: returns (its config, its unfitted pipeline with the drawn hyperparameters)."""
        trial_config = deepcopy(self.config)
        tuning_config = self.config["tasks"][self.task].get("tuning", {})
        # search_options: false -> only the hyperparameters of the model set in config.yaml are tuned
        options = (tuning_config.get("options", {}) or {}) if tuning_config.get("search_options", True) else {}
        for path, choices in options.items():
            _set_path(trial_config, path, trial.suggest_categorical(path, choices))

        task_config = trial_config["tasks"][self.task]
        model_name = task_config["models"]["selected_model"]
        search_space = dict(task_config.get("tuning", {}).get("search_spaces", {}).get(model_name, {}) or {})
        if task_config.get("feature_selection", {}).get("enabled", False):
            search_space.update(task_config["feature_selection"].get("search_spaces", {}) or {})

        # The model can be wrapped: outlier removal -> model__estimator__x, log target -> model__regressor__x
        prefix = "model__"
        if task_config.get("outlier_removal", {}).get("enabled", False):
            prefix += "estimator__"
        if self.task == "regression" and task_config["models"].get("log_target", False):
            prefix += "regressor__"

        params = {}
        for name, spec in search_space.items():
            is_model_param = name.startswith("model__")
            # Optuna name: prefixed with the model, so two models never share a parameter
            value = _suggest(trial, f"{model_name}.{name}" if is_model_param else name, spec)
            params[name.replace("model__", prefix, 1) if is_model_param else name] = value

        pipeline = build_task_pipeline(trial_config, self.task, memory=self.memory).set_params(**params)
        return trial_config, pipeline


def _suggest(trial, name: str, spec: dict):
    """One value of a search-space entry (`type`: int / float / categorical)."""
    if spec["type"] == "int":
        return trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
    if spec["type"] == "float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    if spec["type"] == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Unknown search-space type for {name}: {spec['type']}. Options: int, float, categorical")


def _set_path(config: dict, path: str, value) -> None:
    """Sets config["a"]["b"]["c"] = value for path "a.b.c"."""
    *parents, key = path.split(".")
    node = config
    for part in parents:
        node = node[part]
    node[key] = value


def tune_pipeline(
    search: PipelineSearch,
    X,
    y,
    cv,
    scorer,
    n_trials: int,
    random_state: int,
    n_jobs: int = 1
):
    """
    Runs an Optuna study (seeded TPE sampler) on (X, y). Each trial draws a candidate from `search`
    (pipeline options, model and hyperparameters) and returns its mean CV score over `cv` with
    `scorer` (the selection metric).

    Returns (best_pipeline, study, best_config): an unfitted pipeline built from the best trial, the
    study with every trial (mean score and fold std), and the config of the best trial.
    """
    def objective(trial):
        """Mean CV score of one sampled pipeline; the fold std is kept for the report."""
        _, candidate = search.sample(trial)
        scores = cross_val_score(candidate, X, y, cv=cv, scoring=scorer, n_jobs=n_jobs)
        trial.set_user_attr("std", float(scores.std(ddof=1)))
        return scores.mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)

    # Rebuild the best candidate from the best trial's values
    best_config, best_pipeline = search.sample(optuna.trial.FixedTrial(study.best_params))
    return best_pipeline, study, best_config


def nested_cross_validate(
    search: PipelineSearch,
    X,
    y,
    outer_cv,
    inner_cv,
    scorers: dict,
    selection_metric: str,
    n_trials: int,
    random_state: int,
    n_jobs: int = 1
):
    """
    Honest estimate of the tuning procedure. For every outer fold: tune on the outer-training
    rows (`tune_pipeline` with `inner_cv`, on `selection_metric`), refit the best pipeline on
    them, and score it on the outer-validation rows, which took no part in the tuning.

    Returns (fold_scores, oof_values), as `cross_validate_pipeline` does, with two extra kinds
    of columns: `inner_best` (the tuning score inside that fold) and the values chosen.
    """
    rows = []
    oof_values = np.full(len(X), np.nan)
    for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        best_pipeline, study, _ = tune_pipeline(
            search, X_train, y_train, inner_cv, scorers[selection_metric], n_trials, random_state, n_jobs
        )
        best_pipeline.fit(X_train, y_train)

        train_score = scorers[selection_metric](best_pipeline, X_train, y_train)
        val_scores = {name: scorer(best_pipeline, X_val, y_val) for name, scorer in scorers.items()}
        oof_values[val_idx] = out_of_fold_values(best_pipeline, X_val)
        rows.append({"fold": fold,
                     "train": train_score,
                     "validation": val_scores[selection_metric],
                     "gap": train_score - val_scores[selection_metric], **val_scores,
                     "inner_best": study.best_value, **study.best_params
                    })

    return pd.DataFrame(rows), oof_values


def tuning_report(study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5) -> str:
    """
    Best hyperparameters and top trials of the final study, plus the optimism check (mean
    tuning score vs mean honest score over the outer folds), as text.
    """
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})
    inner, outer = nested_scores["inner_best"].mean(), nested_scores["validation"].mean()
    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f}  (the maximum over all trials -- optimistic)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False).head(top)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.5f}",
        f"  honest score on the outer folds (validation)     mean = {outer:.5f}",
        f"  optimism = {inner - outer:+.5f}   -> report the honest one",
    ]
    return "\n".join(lines)
