"""Fixes errors in the raw data before any modelling.

`clean_dataset` is the function the rest of the project calls (main.py, predict.py). It runs the
cleaning steps in a fixed order: rename columns -> drop empty columns -> correct types ->
placeholder values -> sign errors -> domain rules -> consistency rules.

Each step has its own function, so it can also be used on its own in the EDA notebook. They all
follow the same rules:
- Name: `apply_<what it does>(df, <its settings>)`.
- They change `df` in place. Only `clean_dataset` makes a copy, so the raw data is never modified.
- Their settings come from the `cleaning:` section of config.yaml. An empty setting means the step
  does nothing.
- They work row by row (no information from other rows), so there is no leakage and the same
  cleaning can be applied to train.csv, test.csv or a single purchase. No rows are removed.

`apply_row_removals` is the exception: it removes the empty and duplicate rows, so it compares rows
and is not part of `clean_dataset`. main.py applies it to the training data only, after
`clean_dataset`; data to predict always keeps all its rows.
"""
import numpy as np
import pandas as pd
import re


def apply_column_renames(df: pd.DataFrame, rename_columns: dict) -> None:
    """
    Renames columns via the {"old column name": "new column name"} mapping, in place.
    Columns not in the mapping keep their name.
    """
    df.rename(columns=rename_columns, inplace=True)


def apply_column_drops(df: pd.DataFrame, columns: list[str]) -> None:
    """Removes the listed columns, in place (e.g. columns that are always empty)."""
    df.drop(columns=[col for col in columns if col in df.columns], inplace=True)


def apply_correct_types(df: pd.DataFrame, column_types: dict, date_format: str) -> None:
    """
    Converts all observations in a column to a specified type:
    
        - Columns in `int_columns` get converted to the pandas Int64 type.
        - Columns in `date_columns` get converted to the date type using the specified date format.
    """
    for col in column_types.get("int", []):
        if col not in df.columns: continue
        df[col] = (pd.to_numeric(df[col], errors="coerce")).astype("Int64")

    for col in column_types.get("date", []):
        if col not in df.columns: continue
        
        stripped_values = df[col].astype("string").str.strip()
        df[col] = pd.to_datetime(stripped_values, format=date_format, errors="coerce")


def apply_placeholder_values(df: pd.DataFrame, placeholder_values: dict) -> pd.DataFrame:
    """
    Replaces placeholder values {column: [values]} (codes that mean "unknown", e.g. 1e9) by NaN,
    in place. Returns the number of values replaced per column.
    """
    report_rows = []
    for col, values in placeholder_values.items():
        if col not in df.columns:
            continue

        is_placeholder = df[col].isin(values)
        report_rows.append({"column": col, "placeholder": values, "replaced": int(is_placeholder.sum())})
        df.loc[is_placeholder, col] = np.nan

    return pd.DataFrame(report_rows)



def apply_sign_fixes(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Replaces negative values by their absolute value, in place, for columns where a negative value
    is the right number with a wrong sign. Returns the number of values fixed per column.
    """
    report_rows = []
    for col in columns:
        if col not in df.columns:
            continue

        is_negative = df[col] < 0
        report_rows.append({"column": col, "fixed": int(is_negative.sum())})
        df.loc[is_negative, col] = df.loc[is_negative, col].abs()

    return pd.DataFrame(report_rows)


def apply_domain_rules(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Applies {column: {"min": ..., "max": ...}} domain rules (either bound optional) and sets
    violations to NaN, in place. Returns the number of violations per column.
    """
    report_rows = []
    for col, bounds in rules.items():
        if col not in df.columns:
            continue
        
        numeric = pd.to_numeric(df[col], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        
        report_rows.append({"column": col, "rule": bounds, "violations": int(violations.sum())})
        # assigning NaN, even to no row, turns an integer column (e.g. ID) into floats
        if violations.any():
            df.loc[violations, col] = np.nan
        
    return pd.DataFrame(report_rows)


def apply_consistency_rules(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Checks each rule {name: {"condition": ..., "set_missing": column}} on the rows where all its
    columns are known. The condition is a pandas `eval` expression on the columns, e.g.
    "spend_30d <= spend_90d". Where it fails, the `set_missing` column is set to NaN, in place; a
    rule without `set_missing` is only checked. Returns the number of violations per rule.
    """
    # 1. Rows breaking each rule, all found on the same data so the order of the rules does not matter
    broken = {}
    for name, rule in rules.items():
        condition = rule["condition"]
        columns = [col for col in df.columns if re.search(rf"\b{re.escape(col)}\b", condition)]
        known = df[columns].dropna()
        known = known.astype({col: float for col in known.select_dtypes("number").columns})
        broken[name] = known.index[~known.eval(condition, engine="python")]

    # 2. Set the impossible values to missing
    report_rows = []
    for name, rule in rules.items():
        target = rule.get("set_missing")
        if target:
            df.loc[broken[name], target] = np.nan
        report_rows.append({"rule": name, "violations": len(broken[name]), "set to missing": target or "-"})

    return pd.DataFrame(report_rows).set_index("rule")


def apply_derived_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Fills missing values that can be computed exactly from other columns of the same row. Each rule
    {name: {"column": ..., "formula": ..., "where": ...}} fills `column` where it is missing, `where`
    holds and `formula` can be computed (pandas `eval` expressions on the columns). Rules run in
    order, so a value filled by one rule can be used by the next. Returns the values filled per rule.
    """
    report_rows = []
    for name, rule in rules.items():
        col, expressions = rule["column"], rule["formula"] + " " + rule.get("where", "")
        columns = [c for c in df.columns if re.search(rf"\b{re.escape(c)}\b", expressions)]
        data = df[columns].astype({c: float for c in df[columns].select_dtypes("number").columns})

        value = data.eval(rule["formula"], engine="python")
        applies = data.eval(rule["where"], engine="python").fillna(False).astype(bool) if rule.get("where") else True
        fill = df[col].isna() & applies & value.notna()

        if pd.api.types.is_integer_dtype(df[col]):   # counts and days stay whole numbers
            value = value.round()
        df.loc[fill, col] = value[fill]
        report_rows.append({"rule": name, "column": col, "filled": int(fill.sum())})

    return pd.DataFrame(report_rows).set_index("rule")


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


def apply_row_removals(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    TRAINING DATA ONLY. Removes, in place, the empty rows (every purchase column missing) and then
    the rows identical to an earlier one apart from the ID. Not part of `clean_dataset`, since data to
    predict must keep all its rows. Returns the number of rows removed.
    """
    purchase_columns = [col for col in df.columns
                        if col not in rules["ignore_columns"] and not col.startswith(rules["ignore_prefix"])]
    empty = df.index[df[purchase_columns].isna().all(axis=1)]
    df.drop(index=empty, inplace=True)

    duplicates = df.index[df.drop(columns=rules["id_column"]).duplicated(keep="first")]
    df.drop(index=duplicates, inplace=True)

    return pd.DataFrame({"removed": {"empty rows": len(empty), "duplicate rows": len(duplicates)}})


def clean_dataset(df: pd.DataFrame, cleaning_config: dict) -> pd.DataFrame:
    """Applies the cleaning rules in `cleaning_config`"""
    out = df.copy()

    # Rename columns using the configured mappings
    apply_column_renames(out, cleaning_config.get("rename_columns", {}))

    # Remove columns that carry no information
    apply_column_drops(out, cleaning_config.get("drop_columns", []))

    # Converts columns to their correct types
    apply_correct_types(out, cleaning_config.get("column_types", {}), cleaning_config["date_format"])

    # Replace placeholder values (codes meaning "unknown", e.g. 1e9) by NaNs
    apply_placeholder_values(out, cleaning_config.get("placeholder_values", {}))

    # Fix sign errors
    apply_sign_fixes(out, cleaning_config.get("sign_flip_columns", []))

    # Apply the {column: {"min": ..., "max": ...}} domain rules
    apply_domain_rules(out, cleaning_config.get("domain_rules", {}))

    # Apply the consistency rules and set the impossible values to NaN
    apply_consistency_rules(out, cleaning_config.get("consistency_rules", {}))

    # Use derived values rules to fill missing values that can be computed exactly from other columns
    apply_derived_values(out, cleaning_config.get("derived_values", {}))

    return out