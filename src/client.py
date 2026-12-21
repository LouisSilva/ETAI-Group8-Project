"""
Client interface core: for one purchase (or a CSV of purchases), the probability and decision of a
repeat purchase within 90 days, the expected spend, and what the commercial team should do about it.
Front-ends (main.py client, app/streamlit_app.py) only call this module, so they always agree.

For each purchase:
- probability of returning and decision (threshold from config);
- spend if the customer returns (the regressor) and a spend range from its cross-validation errors;
- expected value = P(return) x spend if they return: the two models combined in one number;
- a commercial segment and action, and whether a retention incentive pays for itself;
- the reasons behind both predictions (SHAP) and any warning about the input.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .explain import Explainer, format_value, readable
from .history import CustomerHistory
from .predict import prepare_features
from .preprocessing import add_features, split_features_target

SEGMENTS = {
    # (will return, high value): (segment, action)
    (True, True): ("Protect (VIP)", "Priority service and account management; no discount needed."),
    (True, False): ("Nurture", "Cross-sell or upsell to grow the basket."),
    (False, True): ("Win back", "Contact before the 90 days end; consider a retention incentive."),
    (False, False): ("Low priority", "Automated reminder only."),
}


class ModelsNotFoundError(FileNotFoundError):
    """The trained models are missing: train both tasks before using the client."""


def incentive_gain(probability, spend, margin_rate: float, incentive_cost: float, incentive_uplift: float) -> np.ndarray:
    """
    Expected margin a retention incentive wins back minus its cost, per customer (> 0: it pays for itself).
    The incentive raises P(return) by `incentive_uplift`, at most up to 1.
    """
    probability, spend = np.asarray(probability, dtype=float), np.asarray(spend, dtype=float)
    return np.minimum(min(incentive_uplift, 1.0), 1 - probability) * spend * margin_rate - incentive_cost


@dataclass
class PurchaseResult:
    """Everything the client interface shows for one purchase."""
    probability: float
    will_return: bool
    threshold: float
    spend_if_return: float
    spend_range: tuple[float, float] | None
    expected_value: float
    segment: str
    action: str
    incentive_gain: float
    reasons_return: list[dict] | None = None      # None = not asked for; empty = the model has none to give
    reasons_spend: list[dict] | None = None
    warnings: list[str] = field(default_factory=list)
    profile: dict | None = None
    customer_id: object = None
    purchase_date: object = None


class Client:
    """Loads the saved models once and scores purchases. Never trains."""

    def __init__(self, config: dict, history: CustomerHistory | None = None):
        """Loads both trained models and the spend range; raises ModelsNotFoundError if a model is missing."""
        self.config = config
        self.settings = config["client"]
        tasks = config["tasks"]
        paths = {"classification": Path(tasks["classification"]["output"]["model_path"]),
                 "regression": Path(tasks["regression"]["output"]["model_path"])}
        missing = [task for task, path in paths.items() if not path.exists()]
        if missing:
            commands = " and ".join(f"`python main.py train {task}`" for task in missing)
            raise ModelsNotFoundError(f"No saved model at {', '.join(str(paths[t]) for t in missing)}. "
                                      f"Train it first with {commands}.")
        self.classifier = joblib.load(paths["classification"])
        self.regressor = joblib.load(paths["regression"])

        range_path = Path(tasks["regression"]["output"].get("spend_range_path", ""))
        self.spend_log_error = json.loads(range_path.read_text())["log_error"] if range_path.is_file() else None

        self.history = history or CustomerHistory(config)
        self._explainers = None

    @classmethod
    def from_pipelines(
        cls,
        config: dict,
        classifier,
        regressor,
        spend_log_error: list[float] | None = None,
        history: CustomerHistory | None = None
    ) -> "Client":
        """
        A client over pipelines given in memory instead of the saved models, e.g. pipelines refitted on the
        development rows to back-test the client's decisions on held-out purchases (notebooks/Explainability.ipynb).
        """
        client = cls.__new__(cls)
        client.config = config
        client.settings = config["client"]
        client.classifier, client.regressor = classifier, regressor
        client.spend_log_error = spend_log_error
        client.history = history or CustomerHistory(config)
        client._explainers = None
        return client

    # ----- Explainers (built on first use) ----- #
    def explainers(self) -> tuple[Explainer, Explainer]:
        """SHAP explainers of both models, built on first use and then reused."""
        if self._explainers is None:
            background = returners = None
            if not all(_is_tree(m) for m in (self.classifier, self.regressor)):
                train = add_features(self.history.train, self.config["preprocessing"])
                background, y_clf, y_reg = split_features_target(train, self.config)
                returners = background[y_clf.eq(1) & y_reg.notna()]  # the rows the regressor learned from

            rows = self.settings.get("shap_background_rows", 200)
            self._explainers = (
                Explainer(self.classifier, background[self.classifier.feature_names_in_] if background is not None else None, rows),
                Explainer(self.regressor, returners[self.regressor.feature_names_in_] if returners is not None else None, rows),
            )

        return self._explainers

    # ----- Scoring ----- #
    def score(self, raw_rows: pd.DataFrame, explain: bool = True, top_k: int | None = None) -> pd.DataFrame:
        """
        Scores purchases given in the raw train.csv/test.csv schema. Returns one row per purchase with the
        prediction columns; with `explain`, also the top reasons of both models (lists of dicts).
        """
        top_k = top_k or self.settings.get("top_reasons", 3)
        cleaned, X = prepare_features(raw_rows, self.config)
        X_clf, X_reg = X[self.classifier.feature_names_in_], X[self.regressor.feature_names_in_]

        probability = self.classifier.predict_proba(X_clf)[:, 1]
        threshold = float(self.settings.get("threshold", 0.5))
        will_return = probability >= threshold
        spend = np.clip(self.regressor.predict(X_reg), 0, None)

        out = pd.DataFrame({
            "ID": cleaned["ID"].to_numpy(),
            "customer_id": cleaned["customer_id"].to_numpy(),
            "purchase_date": cleaned["purchase_date"].dt.date.to_numpy(),
            "probability": probability,
            "will_return": will_return,
            "spend_if_return": spend,
        })

        if self.spend_log_error is not None:
            low, high = self.spend_log_error
            out["spend_low"] = np.clip((1 + spend) * np.exp(low) - 1, 0, None)
            out["spend_high"] = (1 + spend) * np.exp(high) - 1
        out["expected_value"] = probability * spend

        high_value = spend >= float(self.settings["high_value_spend"])
        segments = [SEGMENTS[(bool(r), bool(v))] for r, v in zip(will_return, high_value)]
        out["segment"] = [s for s, _ in segments]
        out["action"] = [a for _, a in segments]
        out["incentive_gain"] = incentive_gain(probability, spend, float(self.settings["margin_rate"]),
                                               float(self.settings["incentive_cost"]),
                                               float(self.settings["incentive_uplift"]))

        if explain:
            explain_return, explain_spend = self.explainers()
            out["reasons_return"] = [self._displayed(explain_return.explain_row(X_clf.iloc[[i]], cleaned.iloc[i], top_k)) for i in range(len(X))]
            out["reasons_spend"] = [self._displayed(explain_spend.explain_row(X_reg.iloc[[i]], cleaned.iloc[i], top_k)) for i in range(len(X))]

        return out

    def _displayed(self, reasons: list[dict]) -> list[dict]:
        """Reasons with category values shown by their display names (e.g. Salesperson 1)."""
        for reason in reasons:
            reason["value"] = self.history.to_display(reason["column"], reason["value"])
        return reasons

    def score_purchase(
        self,
        purchase_date,
        basket: dict,
        customer_id=None,
        overrides: dict | None = None,
        explain: bool = True
    ) -> PurchaseResult:
        """One new purchase: builds its row from the customer's history, then scores it."""
        raw, warnings = self.history.build_row(purchase_date, basket, customer_id, overrides)
        row = self.score(raw, explain=explain).iloc[0]
        if overrides:      # a value that contradicts the rest of the row is emptied by the cleaning rules: say so
            cleaned = prepare_features(raw, self.config)[0].iloc[0]
            warnings += [f"{readable(column)} = {value} contradicts the other values, so it was treated as missing."
                         for column, value in overrides.items()
                         if column in cleaned and pd.isna(cleaned[column]) and not pd.isna(value)]

        spend_range = (float(row["spend_low"]), float(row["spend_high"])) if "spend_low" in row else None

        return PurchaseResult(
            probability=float(row["probability"]), will_return=bool(row["will_return"]),
            threshold=float(self.settings.get("threshold", 0.5)),
            spend_if_return=float(row["spend_if_return"]), spend_range=spend_range,
            expected_value=float(row["expected_value"]), segment=row["segment"], action=row["action"],
            incentive_gain=float(row["incentive_gain"]),
            reasons_return=row["reasons_return"] if explain else None,
            reasons_spend=row["reasons_spend"] if explain else None,
            warnings=warnings,
            profile=self.history.customer_profile(customer_id, as_of=purchase_date) if self.history.is_returning(customer_id, as_of=purchase_date) else None,
            customer_id=customer_id, purchase_date=pd.Timestamp(purchase_date).date(),
        )

    def call_list(self, raw_rows: pd.DataFrame, explain: bool = True) -> pd.DataFrame:
        """
        Ranked call list for the commercial team: every purchase scored, its main reason, sorted by the
        value at stake (expected value for returners, value at risk for the others).
        """
        scored = self.score(raw_rows, explain=explain, top_k=3)
        scored["value_at_risk"] = (1 - scored["probability"]) * scored["spend_if_return"]

        if explain:
            # The strongest reason pointing the same way as the decision ("why will they (not) return?")
            main = [next((r for r in reasons if r["raises"] == decided), reasons[0] if reasons else None)
                    for reasons, decided in zip(scored.pop("reasons_return"), scored["will_return"])]
            scored["main_reason"] = [reason_text(r, "return") if r else "" for r in main]
            scored = scored.drop(columns=["reasons_spend"])

        scored["incentive_pays"] = scored["incentive_gain"] > 0
        order = {"Win back": 0, "Protect (VIP)": 1, "Nurture": 2, "Low priority": 3}
        scored["_rank"] = scored["segment"].map(order)
        scored = scored.sort_values(["_rank", "value_at_risk", "expected_value"], ascending=[True, False, False])
        return scored.drop(columns="_rank").round({"probability": 3, "spend_if_return": 2, "spend_low": 2, "spend_high": 2,
                                                   "expected_value": 2, "incentive_gain": 2, "value_at_risk": 2})


def _is_tree(pipeline) -> bool:
    """Whether the pipeline ends with a tree model, which SHAP explains without background rows."""
    from .explain import _TREE_MODELS, final_model
    return isinstance(final_model(pipeline), _TREE_MODELS)


NO_REASONS = "No reasons: this model gives every purchase the same prediction."


def reason_label(reason: dict) -> str:
    """'Purchases in the last 90 days = 6'."""
    return f"{reason['label']} = {format_value(reason['value'])}"


def reason_text(reason: dict, target: str) -> str:
    """One reason as a sentence; `target` is "return" or "spend"."""
    effect = {"return": ("raises", "lowers", "the chance of returning"),
              "spend": ("raises", "lowers", "the expected spend")}[target]
    verb = effect[0] if reason["raises"] else effect[1]
    return f"{reason_label(reason)} {verb} {effect[2]}"


def format_result(result: PurchaseResult) -> str:
    """The terminal view of one scored purchase."""
    euro = lambda v: f"EUR {v:,.0f}"
    lines = []
    who = f"customer {result.customer_id}" if result.customer_id is not None else "a new customer"
    lines.append(f"Purchase on {result.purchase_date} by {who}")
    lines.append("=" * 60)

    if result.profile:
        p = result.profile
        gap = f"every {p['median_gap_days']:.0f} days" if p.get("median_gap_days") is not None else "n/a"
        rate = f"{p['return_rate_90d']:.0%}" if pd.notna(p.get("return_rate_90d")) else "n/a"
        lines += ["Customer profile (train.csv)",
                  f"  Purchases known       {p['known_purchases']} ({p['first_known_purchase']} to {p['last_known_purchase']})",
                  f"  Average basket        {euro(p['average_basket'])}",
                  f"  Typical gap           {gap}",
                  f"  Returned within 90d   {rate} of past purchases",
                  f"  Busiest months        {', '.join(pd.Timestamp(2000, m, 1).strftime('%b') for m in p['busiest_months'])}",
                  ""]
    else:
        lines += ["Customer profile: no earlier purchases in train.csv (new customer)", ""]

    decision = "WILL RETURN" if result.will_return else "will NOT return"
    lines += ["Prediction",
              f"  Repeat purchase within 90 days   {result.probability:.0%}  -> {decision} (threshold {result.threshold:.0%})",
              f"  Spend in 90 days if they return  {euro(result.spend_if_return)}"
              + (f"  (likely {euro(result.spend_range[0])} to {euro(result.spend_range[1])})" if result.spend_range else ""),
              f"  Expected value (P x spend)       {euro(result.expected_value)}",
              ""]

    gain = result.incentive_gain
    lines += ["Recommendation",
              f"  Segment   {result.segment}",
              f"  Action    {result.action}",
              f"  Incentive {'pays for itself' if gain > 0 else 'does not pay for itself'} "
              f"(expected margin won back minus its cost: {euro(gain)})",
              ""]

    for target, reasons in (("return", result.reasons_return), ("spend", result.reasons_spend)):
        if reasons is not None:
            lines.append(f"Why ({target})")
            lines += [f"  - {reason_text(r, target)}" for r in reasons] or [f"  {NO_REASONS}"]

    if result.warnings:
        lines += ["", "Warnings"] + [f"  ! {w}" for w in result.warnings]

    return "\n".join(lines)
