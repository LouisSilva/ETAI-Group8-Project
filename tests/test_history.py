"""
Checks that the client interface builds the history of a purchase the same way the dataset does:
every train.csv purchase with an earlier purchase of the same customer is rebuilt from those earlier
purchases only, and compared with the values recorded in train.csv.

Run from the project root: `uv run pytest` (or `python -m pytest`).
"""
import numpy as np
import pandas as pd
import pytest

from src.config import load_yaml_config
from src.history import CustomerHistory, HISTORY_COLUMNS, first_purchase_history, matching_history, roll_forward
from src.predict import prepare_features

# Minimum share of rebuilt values equal to train.csv. Cumulative columns miss only where train.csv skips
# a purchase (~1% of rows); the long windows also miss purchases made before train.csv starts (2015).
MIN_MATCH = {column: 0.98 for column in HISTORY_COLUMNS}
MIN_MATCH.update({"purchase_count_180d": 0.96, "spend_180d": 0.96, "purchase_count_365d": 0.93, "spend_365d": 0.93})


@pytest.fixture(scope="module")
def history() -> CustomerHistory:
    """Customer history built from the project config."""
    return CustomerHistory(load_yaml_config())


@pytest.fixture(scope="module")
def backtest(history: CustomerHistory) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuilds the history of every train.csv purchase from the earlier ones, next to the recorded values."""
    rebuilt, recorded = [], []
    for purchases in history.by_customer.values():
        for i in range(1, len(purchases)):
            rebuilt.append(roll_forward(purchases.iloc[:i], purchases.iloc[i]["purchase_date"]))
            recorded.append(purchases.iloc[i][HISTORY_COLUMNS].to_dict())
    return pd.DataFrame(rebuilt), pd.DataFrame(recorded)


@pytest.mark.parametrize("column", HISTORY_COLUMNS)
def test_rebuilt_history_matches_train(backtest: tuple[pd.DataFrame, pd.DataFrame], column: str) -> None:
    """Checks that rebuilt history meets the minimum match rate against train.csv."""
    rebuilt, recorded = backtest
    known = recorded[column].notna()
    got = pd.to_numeric(rebuilt.loc[known, column], errors="coerce").astype(float).to_numpy()
    want = pd.to_numeric(recorded.loc[known, column], errors="coerce").astype(float).to_numpy()
    match = np.isclose(got, want, rtol=1e-4, atol=0.02).mean()
    assert match >= MIN_MATCH[column], f"{column}: {match:.3f} of {known.sum()} rows match"


def test_new_customer_history_is_a_first_purchase(history: CustomerHistory) -> None:
    """Checks that new customers have typical first-purchase values."""
    first = history.train[history.train["prior_purchase_count"] == 0][HISTORY_COLUMNS]
    built = first_purchase_history()
    for column in HISTORY_COLUMNS:
        values = first[column].dropna()
        if len(values) == 0:
            assert pd.isna(built[column]), column           # always empty on first purchases
        elif column != "spend_365d":                        # 365d holds 1e9 placeholders before cleaning
            assert built[column] == values.mode().iat[0], column


def test_build_row_has_the_raw_schema(history: CustomerHistory) -> None:
    """A built row has the columns of train.csv, for returning and new customers."""
    customer = next(iter(history.by_customer))
    row, _ = history.build_row("2025-03-01", {"total_amount_payable": 100.0}, customer_id=customer)
    assert list(row.columns) == history.raw_columns
    assert len(row) == 1
    assert row["prior_purchase_count"].iat[0] >= 1

    new, warnings = history.build_row("2025-03-01", {"total_amount_payable": 100.0}, customer_id=None)
    assert new["prior_purchase_count"].iat[0] == 0
    assert warnings == []


def test_overrides_replace_history(history: CustomerHistory) -> None:
    """Checks that overrides replace history and reject unknown columns."""
    customer = next(iter(history.by_customer))
    row, _ = history.build_row(
        "2025-03-01",
        {"total_amount_payable": 100.0},
        customer_id=customer,
        overrides={"days_since_previous_purchase": 7}
    )

    assert row["days_since_previous_purchase"].iat[0] == 7
    with pytest.raises(ValueError):
        history.build_row("2025-03-01", {"total_amount_payable": 100.0}, overrides={"not_a_column": 1})


@pytest.mark.parametrize("overrides", [
    {"purchase_count_90d": 25},
    {"purchase_count_365d": 1},
    {"purchase_count_365d": 900},
    {"days_since_previous_purchase": 200},
    {"purchase_count_30d": 0}
])
def test_what_if_values_survive_the_cleaning(history: CustomerHistory, overrides: dict[str, int]) -> None:
    """A what-if updates the related counts and spends, so the consistency rules do not empty any of them."""
    customer = max(history.by_customer, key=lambda c: len(history.purchases(c)))
    date = history.purchases(customer)["purchase_date"].iloc[-1] + pd.Timedelta(days=20)
    row, warnings = history.build_row(date, {"total_amount_payable": 100.0}, customer, overrides)
    cleaned, _ = prepare_features(row, history.config)
    for column, value in overrides.items():
        assert cleaned[column].iat[0] == value
    assert cleaned[HISTORY_COLUMNS].notna().all(axis=None)
    assert any("updated too" in w for w in warnings)


@pytest.mark.parametrize("overrides", [
    {"purchase_count_90d": 30, "purchase_count_365d": 4},
    {"days_since_previous_purchase": 200, "purchase_count_90d": 3},
    {"days_since_previous_purchase": 10, "purchase_count_30d": 0}
])
def test_contradictory_what_if_is_refused(history: CustomerHistory, overrides: dict[str, int]) -> None:
    """Checks that conflicting overrides raise a ValueError."""
    customer = max(history.by_customer, key=lambda c: len(history.purchases(c)))
    date = history.purchases(customer)["purchase_date"].iloc[-1] + pd.Timedelta(days=20)
    with pytest.raises(ValueError, match="contradict each other"):
        history.build_row(date, {"total_amount_payable": 100.0}, customer, overrides)


def test_no_what_if_changes_nothing(history: CustomerHistory) -> None:
    """Without a what-if change, no history value is adjusted."""
    values = roll_forward(next(iter(history.by_customer.values())), pd.Timestamp("2026-01-01"))
    assert matching_history(values, values, set()) == {}
    assert matching_history(values, values, {"purchase_frequency"}) == {}
