"""Checks the helpers of the explainability and open-ended analysis (src/analysis.py)."""
import pytest
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis import (LabelledSplits, calibration_table, incentive_sensitivity, interval_coverage, lime_explanation,
                          refit_on_development, segment_backtest, threshold_sweep)
from src.client import incentive_gain

SETTINGS = {"margin_rate": 0.5, "incentive_cost": 25, "incentive_uplift": 0.1}
RNG = np.random.default_rng(0)


def test_calibration_bins_cover_every_row() -> None:
    """Every row falls in one bin, and calibrated predictions match the observed rates."""
    proba = RNG.uniform(size=500)
    y = (RNG.uniform(size=500) < proba).astype(int)
    table = calibration_table(y, proba, n_bins=10)
    assert table["rows"].sum() == 500
    # P = 1.0 falls in the last bin, not an eleventh one
    assert len(calibration_table([1], [1.0], n_bins=10)) == 1
    # predictions drawn to be calibrated: observed rate close to the mean prediction in every bin
    assert (table["observed_rate"] - table["mean_predicted"]).abs().max() < 0.2


def test_interval_coverage_counts_inside_below_above() -> None:
    """Rows are counted as inside, below or above the range, overall and per spend quintile."""
    y = np.arange(1, 101, dtype=float)
    everything = interval_coverage(y, np.full(100, -np.inf), np.full(100, np.inf))
    assert everything.loc["All", "inside"] == 1
    half = interval_coverage(y, np.full(100, 0.0), np.full(100, 50.0))
    assert half.loc["All", ["inside", "above", "below"]].tolist() == [0.5, 0.5, 0.0]
    assert half.loc["Q1", "inside"] == 1 and half.loc["Q5", "above"] == 1


def test_incentive_gain_caps_the_uplift_at_certainty() -> None:
    """The incentive cannot raise a probability above 1."""
    # P = 0.95: an uplift of 0.10 can only add 0.05
    gain = incentive_gain([0.95, 0.5], [1000, 1000], **SETTINGS)
    assert gain.tolist() == pytest.approx([0.05 * 1000 * 0.5 - 25, 0.1 * 1000 * 0.5 - 25])


def test_threshold_sweep_contacts_more_as_the_threshold_rises() -> None:
    """A higher threshold contacts more customers and catches fewer returners."""
    proba = RNG.uniform(size=300)
    y = (RNG.uniform(size=300) < proba).astype(int)
    sweep = threshold_sweep(y, proba, np.full(300, 800.0), SETTINGS)
    assert sweep["contacted"].is_monotonic_increasing
    assert sweep["recall"].is_monotonic_decreasing


def test_incentive_sensitivity_grid_shape_and_direction() -> None:
    """The sensitivity grid has one cell per cost and uplift, and cheap effective incentives pay."""
    share, total = incentive_sensitivity(
        np.full(10, 0.4),
        np.full(10, 1000.0),
        0.5,
        costs=[10, 100],
        uplifts=[0.05, 0.2]
    )

    assert share.shape == total.shape == (2, 2)
    assert share.loc[0.2, 10] == 1 and share.loc[0.05, 100] == 0   # cheap and effective pays; dear and weak does not
    assert total.loc[0.2, 10] == pytest.approx(10 * (0.2 * 1000 * 0.5 - 10))


def test_segment_backtest_uses_spend_of_returners_only() -> None:
    """The back-test averages the spend of returning customers only."""
    scored = pd.DataFrame({
        "segment": ["A", "A", "B"],
        "probability": [0.8, 0.6, 0.2],
        "spend_if_return": [100.0, 300.0, 50.0]
    })

    table = segment_backtest(scored, y_clf=[1, 0, 0], y_reg=[500.0, 900.0, np.nan])
    assert table.loc["A", "actual_return"] == 0.5
    assert table.loc["A", "actual_spend_mean"] == 500   # the 900 of a non-returner is ignored
    assert np.isnan(table.loc["B", "actual_spend_mean"])


def test_refit_is_seeded_and_leaves_the_original_alone() -> None:
    """Refitting is seeded, so two refits agree, and the original pipeline is not modified."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import TargetEncoder

    X = pd.DataFrame({"category": RNG.choice(list("abcdef"), size=400), "number": RNG.normal(size=400)})
    y = pd.Series((RNG.uniform(size=400) < 0.5).astype(int))
    prep = ColumnTransformer([
        ("encode", TargetEncoder(cv=StratifiedKFold(5, shuffle=True)), ["category"]),
        ("numeric", "passthrough", ["number"])
    ])

    pipeline = Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=20))])
    first = refit_on_development(pipeline, X, y).predict_proba(X)
    second = refit_on_development(pipeline, X, y).predict_proba(X)

    assert np.array_equal(first, second)
    assert pipeline.named_steps["prep"].transformers[0][1].cv.random_state is None   # original not seeded


def test_raw_rows_follow_the_requested_order() -> None:
    """Raw rows come back in the order asked, without duplicates."""
    raw = pd.DataFrame({"ID": [10, 11, 12, 12], "value": [0, 1, 2, 2]})   # a duplicate row, as in train.csv
    cleaned = pd.DataFrame({"ID": [10, 11, 12]}, index=[0, 1, 2])
    splits = LabelledSplits(raw, cleaned, *[None] * 9)
    assert splits.raw_rows(pd.DataFrame(index=[2, 0]))["ID"].tolist() == [12, 10]


def _toy_data(n: int = 300) -> tuple[pd.DataFrame, pd.Series]:
    """Two columns: one that drives the target and one that does not."""
    X = pd.DataFrame({"signal": RNG.normal(size=n), "noise": RNG.normal(size=n)})
    return X, X["signal"]


def _pipeline(model: BaseEstimator) -> Pipeline:
    """Scaling followed by the given model."""
    prep = ColumnTransformer([("numeric", StandardScaler(), ["signal", "noise"])])
    return Pipeline([("prep", prep), ("model", model)])


def test_lime_finds_the_signal_and_its_direction() -> None:
    """LIME ranks the signal first with the right sign, also for a log-target regressor."""
    X, signal = _toy_data()
    classifier = _pipeline(RandomForestClassifier(n_estimators=50, random_state=0)).fit(X, (signal > 0).astype(int))
    weights = lime_explanation(classifier, X, X.iloc[[0]].assign(signal=2.0), num_samples=500)
    assert list(weights.index) == ["noise", "signal"]   # merged back to input columns
    assert weights.abs().idxmax() == "signal" and weights["signal"] > 0

    # Log-target regressor: LIME explains the inner model, and the sign must not flip
    regressor = _pipeline(TransformedTargetRegressor(LinearRegression(), func=np.log1p, inverse_func=np.expm1))
    regressor.fit(X, np.expm1(2 + signal))
    weights = lime_explanation(regressor, X, X.iloc[[0]].assign(signal=2.0), num_samples=500)
    assert weights.abs().idxmax() == "signal" and weights["signal"] > 0
