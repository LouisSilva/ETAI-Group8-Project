"""Data diagnostics: checks that measure problems in the data, without changing it.

Used in the EDA notebook (notebooks/EDA.ipynb), not by main.py. Each finding becomes a rule in
config.yaml, applied by `clean_dataset` (src/cleaning.py). Every function returns a report and
leaves the data it receives unchanged.
"""
import numpy as np
import pandas as pd
import re
from scipy.stats import chi2_contingency


def find_negative_values(df: pd.DataFrame, exclude: list[str] = ()) -> pd.DataFrame:
    """Numeric columns with negative values: count, number of distinct values, min and max."""
    rows = {}
    for col in df.select_dtypes("number").columns:
        if col in exclude:
            continue

        negative_values = df.loc[df[col] < 0, col]
        if negative_values.empty:
            continue

        rows[col] = {
            "negative values": len(negative_values),
            "distinct negative values": negative_values.nunique(),
            "min": negative_values.min(),
            "max": negative_values.max(),
        }

    return pd.DataFrame(rows).T


def check_sign_errors(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Counts the negative values that become correct once the sign is removed. Each rule gives the
    true value: {"min_column": c} (at least c) or {"numerator": a, "denominator": b} (exactly a / b).
    """
    rows = []
    for col, rule in rules.items():
        negative = df[col] < 0
        without_sign = df.loc[negative, col].abs().astype(float)

        if "min_column" in rule:
            test = f"|value| >= {rule['min_column']}"
            lower_bound = df.loc[negative, rule["min_column"]].astype(float)
            matches = without_sign >= lower_bound - 0.01   # tolerance for rounding to the cent
        else:
            test = f"|value| == {rule['numerator']} / {rule['denominator']}"
            numerator = df.loc[negative, rule["numerator"]].astype(float)
            denominator = df.loc[negative, rule["denominator"]].astype(float)
            matches = np.isclose(without_sign, numerator / denominator)

        rows.append({
            "column": col,
            "negative values": int(negative.sum()),
            "test": test,
            "match without the sign": int(matches.sum()),
        })

    return pd.DataFrame(rows)


def check_recency_rule(df: pd.DataFrame, days_column: str, count_column: str, window_days: int) -> pd.DataFrame:
    """
    A purchase less than `window_days` ago must be counted in `count_column`. Checks the rule on the
    valid rows, then counts the negative rows it rules out as sign errors.
    """
    days = df[days_column]
    no_recent_purchase = df[count_column] == 0

    within_window = days.between(0, window_days - 1)
    negative = days < 0
    sign_flip_impossible = negative & (days.abs() < window_days) & no_recent_purchase

    return pd.DataFrame(
        {"rows": [int(within_window.sum()), int(negative.sum())],
        f"{count_column} = 0 (contradiction)": [
            int((within_window & no_recent_purchase).sum()),
            int(sign_flip_impossible.sum()),
            ],
        },
        index=[
            f"valid rows, {days_column} < {window_days}",
            f"negative rows, |{days_column}| < {window_days}",
        ],
    )


def check_derived_values(df: pd.DataFrame, rules: dict, tolerance: float = 0.01) -> pd.DataFrame:
    """
    For each rule of `apply_derived_values`: on the rows where the column is known, how often the
    formula gives the same value, and how many missing values the rule could fill.
    """
    results = {}
    for name, rule in rules.items():
        col, expressions = rule["column"], rule["formula"] + " " + rule.get("where", "")
        columns = [c for c in df.columns if re.search(rf"\b{re.escape(c)}\b", expressions)] + [col]
        data = df[columns].astype({c: float for c in df[columns].select_dtypes("number").columns})

        value = data.eval(rule["formula"], engine="python")
        applies = data.eval(rule["where"], engine="python").fillna(False).astype(bool) if rule.get("where") else True
        observed = applies & data[col].notna() & value.notna()
        results[name] = {
            "rows where both are known": int(observed.sum()),
            "formula matches": int(((data[col] - value).abs() <= tolerance)[observed].sum()),
            "missing values it can fill": int((applies & data[col].isna() & value.notna()).sum()),
        }
    return pd.DataFrame(results).T


def find_empty_rows(df: pd.DataFrame, ignore_columns: list[str], ignore_prefix: str) -> pd.Series:
    """True for the rows where every column is missing, apart from `ignore_columns` and the columns starting with `ignore_prefix`."""
    columns = [col for col in df.columns if col not in ignore_columns and not col.startswith(ignore_prefix)]
    return df[columns].isna().all(axis=1)


def find_duplicate_rows(df: pd.DataFrame, id_column: str) -> pd.Series:
    """True for the rows identical to an earlier row on every column except `id_column`."""
    return df.drop(columns=id_column).duplicated(keep="first")


def missingness_vs_target(df: pd.DataFrame, columns: list[str], target: str, rows: dict | None = None) -> pd.DataFrame:
    """
    Tests, for each column, whether being missing is linked to a binary `target`: number of missing
    values, target rate when missing and when present, p-value of the chi-square test of independence
    and Cramér's V (0 = no link, 1 = perfect link). `rows` ({column: boolean mask}) restricts the test
    of a column to some rows.
    """
    results = {}
    for col in columns:
        mask = rows.get(col, slice(None)) if rows else slice(None)
        missing, y = df.loc[mask, col].isna(), df.loc[mask, target]
        table = pd.crosstab(missing, y)
        if table.shape != (2, 2):   # nothing missing, or a single target class
            continue
        chi2, p_value, _, _ = chi2_contingency(table, correction=False)
        results[col] = {
            "missing": int(missing.sum()),
            "target rate if missing (%)": round(y[missing].mean() * 100, 1),
            "target rate if present (%)": round(y[~missing].mean() * 100, 1),
            "p-value": round(p_value, 3),
            "Cramér's V": round(np.sqrt(chi2 / table.values.sum()), 3),
        }
    return pd.DataFrame(results).T

# ----- Trends and seasonality (EDA 2.1) ----- #

def rate_by_period(target: pd.Series, period: pd.Series, z: float = 1.96) -> pd.DataFrame:
    """
    Rate of a binary `target` per value of `period` (a month, a weekday...), with the number of rows and
    a 95% Wilson interval, which stays inside [0, 1] and is reliable for small groups.
    """
    grouped = pd.DataFrame({"y": target.astype(float), "period": period}).dropna().groupby("period")["y"]
    n, rate = grouped.size(), grouped.mean()
    centre = (rate + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return pd.DataFrame({"rows": n, "rate": rate, "low": centre - half, "high": centre + half})


def chi2_with_cramers_v(a: pd.Series, b: pd.Series) -> dict:
    """
    Chi-square test of independence between two categorical series, with Cramér's V as effect size
    (0 = independent, 1 = one determines the other; around 0.1 is small, 0.3 medium, 0.5 large).
    """
    table = pd.crosstab(a, b)
    chi2, p_value, dof, _ = chi2_contingency(table)
    v = np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))
    return {"chi2": round(float(chi2), 1), "dof": int(dof), "p_value": float(p_value), "cramers_v": round(float(v), 3)}


def seasonal_strength(stl_result) -> float:
    """
    Strength of the seasonal part of an STL decomposition: max(0, 1 - Var(residual) / Var(seasonal + residual)).
    0 = no seasonality, 1 = the series is all season; above about 0.6 is a strong seasonal pattern.
    """
    resid, seasonal = np.asarray(stl_result.resid), np.asarray(stl_result.seasonal)
    return float(max(0.0, 1 - np.var(resid) / np.var(seasonal + resid)))
