"""
Customer history for the client interface: builds the row of ONE new purchase in the raw train.csv
schema, so it goes through exactly the same cleaning, features and models as test.csv.

- Returning customer: train.csv holds each customer's purchases in order (the purchase count grows by
  exactly 1 between consecutive rows in 99% of cases), so the history columns of a new purchase are
  computed from the customer's last known purchase and the dates and amounts of the earlier ones.
- New customer: the history columns are set exactly as on the first purchases of train.csv
  (counts and spends 0, means, deviations and gaps empty).

Only train.csv and clientes.csv are used, never other new purchases, as the brief requires.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_data, join_clients
from .cleaning import clean_dataset
from .explain import readable

# History columns computed from the customer's past purchases (cleaned names)
HISTORY_COLUMNS = [
    "days_since_previous_purchase", "customer_tenure_days", "prior_purchase_count", "prior_total_spend",
    "prior_mean_purchase_value", "prior_std_purchase_value", "prior_min_purchase_value",
    "prior_max_purchase_value", "prior_mean_gap_days", "prior_std_gap_days",
    "purchase_count_30d", "spend_30d", "purchase_count_90d", "spend_90d",
    "purchase_count_180d", "spend_180d", "purchase_count_365d", "spend_365d",
]
WINDOWS_DAYS = (30, 90, 180, 365)

# Basket amounts that can be derived from the amount payable with the proportions of a reference basket
AMOUNT_COLUMNS = ["gross_total", "net_total", "total_tax", "total_shipping", "total_global_discount",
                  "total_line_item_discount", "cost"]
COUNT_COLUMNS = ["details_count", "invoice_count_current_purchase"]
CATEGORICAL_COLUMNS = ["payment_type", "salesperson", "commercial_zone", "transport_method", "warehouse",
                       "document_series"]


class CustomerHistory:
    """The cleaned purchases of train.csv, indexed by customer, to build new purchase rows."""

    def __init__(self, config: dict, train: pd.DataFrame | None = None):
        """Loads and cleans train.csv once, and groups the purchases by customer."""
        self.config = config
        cleaning = config["cleaning"]
        self.rename = cleaning["rename_columns"]                    # raw name -> cleaned name
        self.raw_name = {new: old for old, new in self.rename.items()}

        if train is None:
            raw = load_data(config["data"]["csv_paths"]["train"])
            clients = load_data(config["data"]["csv_paths"]["clients"])
            train = clean_dataset(join_clients(raw, clients, **config["data"]["join_clients"]), cleaning)
        self.train = (train.dropna(subset=["purchase_date"])
                      .sort_values(["customer_id", "purchase_date", "prior_purchase_count"], kind="stable"))
        self.by_customer = {cid: rows for cid, rows in self.train.groupby("customer_id")}
        self.raw_columns = list(load_data(config["data"]["csv_paths"]["train"]).columns)
        self.known_ids = set(load_data(config["data"]["csv_paths"]["clients"])["customer_id"])
        # Display names of anonymised categories ({column: {raw: prefix in the data, shown: prefix on screen}})
        self.display_labels = config.get("client", {}).get("display_labels", {}) or {}

    # ----- Display names of categories ----- #
    def to_display(self, column: str, value):
        """'VLOOKUP Master 1' -> 'Salesperson 1' for the columns in client.display_labels; other values unchanged."""
        label = self.display_labels.get(column)
        if label and isinstance(value, str) and value.startswith(label["raw"]):
            return label["shown"] + value[len(label["raw"]):]
        return value

    def to_raw(self, column: str, value):
        """'Salesperson 1' -> 'VLOOKUP Master 1', so the data's own values reach the model. Raw values pass through."""
        label = self.display_labels.get(column)
        if label and isinstance(value, str) and value.startswith(label["shown"]):
            return label["raw"] + value[len(label["shown"]):]
        return value

    # ----- Lookups ----- #
    def purchases(self, customer_id, as_of=None) -> pd.DataFrame:
        """Returns all known purchases for a specific customer, or only those strictly before the specified date."""
        rows = self.by_customer.get(customer_id, self.train.iloc[:0])

        if as_of is None:
            return rows

        date = pd.Timestamp(as_of).normalize()
        return rows.loc[rows["purchase_date"] < date]

    def is_returning(self, customer_id, as_of=None) -> bool:
        """Whether the customer has purchases in train.csv before `as_of`."""
        return customer_id is not None and not self.purchases(customer_id, as_of).empty

    # ----- History of a new purchase ----- #
    def history_features(self, customer_id, purchase_date: pd.Timestamp) -> dict:
        """
        History columns of a purchase made by `customer_id` on `purchase_date`, from the customer's
        purchases in train.csv before that date. A customer without earlier purchases gets the values
        of a first purchase.
        """
        purchase_date = pd.Timestamp(purchase_date).normalize()
        past = self.purchases(customer_id, as_of=purchase_date)

        if past.empty:
            return first_purchase_history()

        return roll_forward(past, purchase_date)

    def customer_track_record(self, customer_id, purchase_date: pd.Timestamp) -> float:
        """
        Share of the customer's earlier purchases followed by another purchase within 90 days, using
        only purchases whose 90-day window had closed before `purchase_date` (no leakage). NaN when
        there is none. Reserved for a future model feature; shown in the customer profile today.
        """
        past = self.purchases(customer_id)
        closed = past[past["purchase_date"] + pd.Timedelta(days=90) < purchase_date]
        labels = pd.to_numeric(closed.get("repeat_purchase_90d"), errors="coerce").dropna()
        return float(labels.mean()) if len(labels) else np.nan

    # ----- The new purchase row ----- #
    def build_row(
        self,
        purchase_date,
        basket: dict,
        customer_id=None,
        overrides: dict | None = None,
        row_id: int = 0
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        One purchase in the raw train.csv schema, ready for `predict`, and the warnings about it.

        `basket` holds the purchase's own columns, with cleaned names (total_amount_payable, salesperson,
        ...). Amounts that are not given follow the proportions of the customer's last basket (or the
        median basket of train.csv for a new customer), scaled to `total_amount_payable`; categories that
        are not given repeat the customer's last purchase (or the most common value). `overrides`
        replaces any column afterwards, history columns included.
        """
        warnings = []
        date = pd.Timestamp(purchase_date).normalize()

        # All purchases available at prediction time
        available = self.train.loc[self.train["purchase_date"] < date]

        # This customer's purchases available at prediction time
        past = self.purchases(customer_id, as_of=date)
        reference = None if past.empty else past.iloc[-1]

        if customer_id is not None and past.empty:
            if customer_id in self.known_ids:
                warnings.append(f"Customer {customer_id} has no purchases in train.csv before {date.date()}: treated as a new customer (their clientes.csv details are used).")
            else:
                warnings.append(f"Customer {customer_id} is unknown in train.csv and clientes.csv: treated as a new customer.")

        if reference is not None:
            gap = (date - reference["purchase_date"]).days
            if gap < 0:
                warnings.append(f"The date is before the customer's last known purchase ({reference['purchase_date'].date()}); "
                                "only the purchases before it are used.")
            elif gap > self.config.get("client", {}).get("history_warning_days", 120):
                warnings.append(f"History is known up to {reference['purchase_date'].date()} ({gap} days before this purchase). "
                                "If the customer bought since, change their recent activity (the what-if sliders in the app, --set in the terminal).")

        row = {"ID": row_id, "customer_id": customer_id if customer_id is not None else np.nan,
               "purchase_date": date.strftime(self.config["cleaning"]["date_format"]), "random_noise": 0.0}
        row.update(self.history_features(customer_id, date))
        row.update(self._basket(basket, reference, available))

        for col in CATEGORICAL_COLUMNS:
            if pd.notna(row.get(col)) and row[col] not in set(available[col].dropna()):
                warnings.append(f"{col} = '{self.to_display(col, row[col])}' never appears in train.csv: the model treats it as unseen.")

        before = dict(row)
        for col, value in (overrides or {}).items():
            if col not in row and col not in self.raw_name and col not in self.rename.values():
                raise ValueError(f"Unknown column in overrides: {col!r}")
            row[col] = self.to_raw(col, value)

        adjusted = matching_history(before, row, set(overrides or {}))
        if adjusted:
            row.update(adjusted)
            shown = [f"{readable(c)} = {v}" for c, v in adjusted.items() if not c.endswith("spend") and not c.startswith("spend")]
            if shown:
                warnings.append("To match what you changed, these were updated too, with the spend that goes with them: "
                                + "; ".join(shown) + ".")

        raw = pd.DataFrame([{self.raw_name.get(c, c): v for c, v in row.items()}])
        return raw.reindex(columns=self.raw_columns), warnings

    def _basket(
        self,
        basket: dict,
        reference: pd.Series | None,
        available: pd.DataFrame
    ) -> dict:
        """The purchase's own columns: given values first, the rest from the reference basket."""
        basket = dict(basket)
        if "total_amount_payable" not in basket:
            raise ValueError("The basket needs at least total_amount_payable.")
        payable = float(basket["total_amount_payable"])

        if reference is not None and pd.notna(reference.get("total_amount_payable")) and reference["total_amount_payable"] > 0:
            ref_payable = float(reference["total_amount_payable"])
            ratios = {c: reference.get(c) / ref_payable for c in AMOUNT_COLUMNS}
            counts = {c: reference.get(c) for c in COUNT_COLUMNS}
            categories = {c: reference.get(c) for c in CATEGORICAL_COLUMNS}
        else:
            positive = available[available["total_amount_payable"] > 0]
            ratios = {c: (positive[c] / positive["total_amount_payable"]).median() for c in AMOUNT_COLUMNS}
            counts = {c: available[c].median() for c in COUNT_COLUMNS}
            categories = {c: available[c].mode().get(0, np.nan) for c in CATEGORICAL_COLUMNS}

        out = {"total_amount_payable": payable}
        for c in AMOUNT_COLUMNS:
            out[c] = basket.get(c, round(payable * ratios[c], 2) if pd.notna(ratios[c]) else np.nan)
        for c in COUNT_COLUMNS:
            out[c] = basket.get(c, int(counts[c]) if pd.notna(counts[c]) else np.nan)
        for c in CATEGORICAL_COLUMNS:
            out[c] = self.to_raw(c, basket[c]) if c in basket else categories[c]
        return out

    # ----- Profile shown by the client interface ----- #
    def customer_profile(self, customer_id, as_of=None) -> dict:
        """A summary of the customer's purchases known before as_of in train.csv."""
        past = self.purchases(customer_id, as_of=as_of)
        if past.empty:
            return {"customer_id": customer_id, "known_purchases": 0}

        as_of = (
            pd.Timestamp(as_of).normalize()
            if as_of is not None
            else past["purchase_date"].max() + pd.Timedelta(days=1)
        )

        dates = past["purchase_date"]
        amounts = past["total_amount_payable"]

        gaps = dates.diff().dt.days.dropna()
        months = dates.dt.month.value_counts()
        first = past.iloc[0]

        return {
            "customer_id": customer_id,
            "known_purchases": len(past),
            "first_known_purchase": dates.min().date(),
            "last_known_purchase": dates.max().date(),
            "total_purchases_ever": int(past.iloc[-1]["prior_purchase_count"] + 1) if pd.notna(past.iloc[-1]["prior_purchase_count"]) else len(past),
            "tenure_days_at_first_known": int(first["customer_tenure_days"]) if pd.notna(first["customer_tenure_days"]) else None,
            "average_basket": float(amounts.mean()),
            "median_gap_days": float(gaps.median()) if len(gaps) else None,
            "return_rate_90d": self.customer_track_record(customer_id, as_of),
            "busiest_months": [int(m) for m in months.index[:3]],
            "dates": dates.dt.date.tolist(),
            "amounts": amounts.round(2).tolist(),
        }


def first_purchase_history() -> dict:
    """History columns of a first purchase, as in train.csv: counts and spends 0, the rest empty."""
    out = {c: np.nan for c in HISTORY_COLUMNS}
    out.update({"customer_tenure_days": 0, "prior_purchase_count": 0, "prior_total_spend": 0.0})
    for days in WINDOWS_DAYS:
        out[f"purchase_count_{days}d"], out[f"spend_{days}d"] = 0, 0.0
    return out


def matching_history(before: dict, after: dict, changed: set[str]) -> dict:
    """
    The history columns to update after a what-if that changed the columns `changed` (history `before` and
    `after` it), so the history still describes a possible customer: no purchase in a window shorter than the
    gap since the last one, at least one in a longer window, and no more purchases in a window than in a longer
    one. Without this, the cleaning rules would see a contradiction and empty the changed value. Spends follow
    the counts at the window's average purchase value. Columns in `changed` are never touched: if two of them
    contradict each other, a ValueError says which.
    """
    gap_column = "days_since_previous_purchase"
    windows = {f"purchase_count_{days}d": days for days in WINDOWS_DAYS}
    counts = [*windows, "prior_purchase_count"]
    spends = [f"spend_{days}d" for days in WINDOWS_DAYS] + ["prior_total_spend"]

    if not changed & {gap_column, *counts}:
        return {}

    new = {c: after[c] for c in [gap_column] + counts + spends}
    if any(pd.isna(v) for v in new.values()):      # e.g. a new customer: no gap to keep consistent
        return {}

    def contradiction(first: str, second: str) -> ValueError:
        """Error naming two values that cannot both be true."""
        return ValueError(f"These two values contradict each other: {readable(first)} = {after[first]:g} and "
                          f"{readable(second)} = {after[second]:g}.")

    fixed = [c for c in counts if c in changed]
    for short, long in zip(fixed, fixed[1:]):
        if new[short] > new[long]:
            raise contradiction(short, long)

    # The gap: at most the window that has a purchase, longer than the window that has none
    for count in [c for c in reversed(fixed) if c in windows]:
        possible = new[gap_column] <= windows[count] if new[count] > 0 else new[gap_column] > windows[count]
        if not possible and gap_column in changed:
            raise contradiction(gap_column, count)
        if not possible:
            new[gap_column] = windows[count] if new[count] > 0 else windows[count] + 1

    if new[gap_column] != before[gap_column]:
        for count, days in windows.items():
            if count not in changed:
                new[count] = max(new[count], 1) if new[gap_column] <= days else 0

    for i, count in enumerate(counts):
        if count in changed:
            for j, other in enumerate(counts):
                if other not in changed:
                    new[other] = min(new[other], new[count]) if j < i else max(new[other], new[count])

    mean = after["prior_mean_purchase_value"]
    mean = 0.0 if pd.isna(mean) else float(mean)
    floor = 0.0     # a window's spend is at least that of the shorter window inside it
    for count, spend in zip(counts, spends):
        if spend not in changed:
            if new[count] != before[count]:
                new[spend] = new[count] * (before[spend] / before[count] if before[count] else mean)
            new[spend] = float(max(new[spend], floor))
        floor = new[spend]

    return {c: round(v, 2) if c in spends else int(v) for c, v in new.items() if c not in changed and v != after[c]}


def _add_value(count: float, mean: float, std: float, value: float) -> tuple[float, float, float]:
    """Count, mean and sample standard deviation (ddof=1) after adding `value` to a set of numbers."""
    if pd.isna(count) or count == 0 or pd.isna(mean):
        return 1, value, np.nan
    count, mean = float(count), float(mean)
    sum_squares = (count - 1) * (0.0 if pd.isna(std) else std) ** 2 + count * mean ** 2 + value ** 2
    new_count = count + 1
    new_mean = (count * mean + value) / new_count
    variance = max(sum_squares - new_count * new_mean ** 2, 0.0) / (new_count - 1)
    return new_count, new_mean, float(np.sqrt(variance))


def roll_forward(past: pd.DataFrame, purchase_date: pd.Timestamp) -> dict:
    """
    History columns of a purchase on `purchase_date`, given the customer's earlier purchases `past`
    (oldest first). The cumulative statistics are the last purchase's own history plus that purchase;
    the 30/90/180/365-day windows count the known purchases whose age is at most that many days.
    """
    last = past.iloc[-1]
    gap = float((purchase_date - last["purchase_date"]).days)
    count = last["prior_purchase_count"]
    payable = last["total_amount_payable"]
    out = {"days_since_previous_purchase": gap}

    out["customer_tenure_days"] = last["customer_tenure_days"] + gap if pd.notna(last["customer_tenure_days"]) else np.nan
    out["prior_purchase_count"] = count + 1 if pd.notna(count) else len(past)
    out["prior_total_spend"] = last["prior_total_spend"] + payable if pd.notna(last["prior_total_spend"]) else np.nan

    _, mean, std = _add_value(count, last["prior_mean_purchase_value"], last["prior_std_purchase_value"], payable)
    out["prior_mean_purchase_value"], out["prior_std_purchase_value"] = mean, std
    out["prior_min_purchase_value"] = np.nanmin([last["prior_min_purchase_value"], payable])
    out["prior_max_purchase_value"] = np.nanmax([last["prior_max_purchase_value"], payable])

    # Gaps between the earlier purchases: the last purchase's gaps plus its own gap to the one before it
    if pd.isna(count) or count == 0:
        out["prior_mean_gap_days"], out["prior_std_gap_days"] = np.nan, np.nan
    else:
        _, gap_mean, gap_std = _add_value(count - 1, last["prior_mean_gap_days"], last["prior_std_gap_days"],
                                          last["days_since_previous_purchase"])
        out["prior_mean_gap_days"], out["prior_std_gap_days"] = gap_mean, gap_std

    age = (purchase_date - past["purchase_date"]).dt.days
    for days in WINDOWS_DAYS:
        inside = age <= days
        out[f"purchase_count_{days}d"] = int(inside.sum())
        out[f"spend_{days}d"] = float(past.loc[inside, "total_amount_payable"].sum())
    return out
