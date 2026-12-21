"""Checks the calendar features computed from the purchase date (src/preprocessing.py)."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_yaml_config
from src.preprocessing import CALENDAR_FEATURES, add_calendar_features, add_features

CONFIG = {"enabled": True, "cycle_months": 12, "spike_months": [3, 7, 11], "features": list(CALENDAR_FEATURES)}


def frame(dates: list[str | None] | pd.DatetimeIndex) -> pd.DataFrame:
    """Frame with only a purchase_date column."""
    return pd.DataFrame({"purchase_date": pd.to_datetime(dates)})


def test_month_lies_on_a_circle() -> None:
    """Sine and cosine place each month on a circle, the same point every year."""
    out = add_calendar_features(frame(pd.date_range("2020-01-15", periods=25, freq="MS")), CONFIG)
    assert np.allclose(out["month_sin"] ** 2 + out["month_cos"] ** 2, 1)
    # the same month one year later gets the same point
    assert np.allclose(out[["month_sin", "month_cos"]].iloc[0], out[["month_sin", "month_cos"]].iloc[12])


def test_spike_month_flags_exactly_the_configured_months() -> None:
    """Only the configured peak months are flagged."""
    out = add_calendar_features(frame(pd.date_range("2021-01-10", periods=12, freq="MS")), CONFIG)
    flagged = out.loc[out["spike_month"] == 1, "purchase_date"].dt.month.tolist()
    assert flagged == [3, 7, 11]


def test_days_to_next_spike() -> None:
    """Days to the next peak month, including across the year end."""
    out = add_calendar_features(frame(["2021-03-01", "2021-03-02", "2021-07-02", "2021-11-02", "2021-02-28"]), CONFIG)
    days = out["days_to_next_spike"].tolist()
    assert days[0] == 0                       # first day of a peak month
    assert days[1] == 121                     # 2 Mar -> 1 Jul
    assert days[2] == 122                     # 2 Jul -> 1 Nov, the longest gap
    assert days[3] == 119                     # 2 Nov -> 1 Mar of the next year
    assert days[4] == 1                       # 28 Feb -> 1 Mar
    all_days = add_calendar_features(frame(pd.date_range("2019-01-01", "2021-12-31")), CONFIG)["days_to_next_spike"]
    assert all_days.between(0, 122).all()


def test_missing_dates_give_missing_features() -> None:
    """A missing date gives missing calendar features."""
    out = add_calendar_features(frame([None, "2021-05-05"]), CONFIG)
    assert out.loc[0, list(CALENDAR_FEATURES)].isna().all()
    assert out.loc[1, list(CALENDAR_FEATURES)].notna().all()


def test_disabled_adds_nothing() -> None:
    """Disabled calendar features add no column."""
    df = frame(["2021-05-05"])
    assert add_calendar_features(df, {**CONFIG, "enabled": False}).columns.tolist() == ["purchase_date"]


def test_unknown_feature_is_refused() -> None:
    """An unknown calendar feature raises an error."""
    with pytest.raises(ValueError):
        add_calendar_features(frame(["2021-05-05"]), {**CONFIG, "features": ["moon_phase"]})


def test_add_features_uses_the_config() -> None:
    """add_features adds exactly the calendar features enabled in config.yaml."""
    config = load_yaml_config()
    df = frame(["2021-05-05"])
    out = add_features(df, {"engineered_features": {}, "calendar_features": config["preprocessing"]["calendar_features"]})
    enabled = config["preprocessing"]["calendar_features"]["enabled"]
    expected = set(config["preprocessing"]["calendar_features"]["features"]) if enabled else set()
    assert set(out.columns) - {"purchase_date"} == expected
