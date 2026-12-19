"""Plotting functions for the EDA notebook (Plotly).

Each function builds and returns a figure without showing it, so the notebook can display it as the
last line of a cell or adjust it first (`fig.update_layout(...)`). They are not used by the pipeline.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def donut_chart(counts: pd.Series, title: str) -> go.Figure:
    """Donut of `counts` (index = category names), with each category's share and count."""
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.5,
        textinfo="percent+value",
        sort=False,   # keep the order of `counts`
    ))
    fig.update_layout(title=title, height=400)
    return fig


def counts_and_rate(counts: pd.Series, rate: pd.Series, overall_rate: float, title: str,
                    x_label: str, count_label: str, rate_label: str) -> go.Figure:
    """
    Bars of `counts` and a line of `rate` (in %) on a second axis, sharing the same index (e.g. years),
    with the overall rate as a dashed reference line.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=counts.index, y=counts.values, name=count_label, opacity=0.5),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=rate.index, y=rate.values, name=rate_label, mode="lines+markers"),
                  secondary_y=True)
    fig.add_hline(y=overall_rate, line_dash="dash", secondary_y=True, annotation_text="overall")

    fig.update_layout(title=title, xaxis_title=x_label, height=400)
    fig.update_yaxes(title_text=count_label, secondary_y=False)
    fig.update_yaxes(title_text=rate_label, range=[0, 100], secondary_y=True)
    return fig


def histograms(series: dict[str, pd.Series], title: str, nbins: int = 60) -> go.Figure:
    """One histogram per entry of `series` ({panel title: values}), side by side."""
    fig = make_subplots(rows=1, cols=len(series), subplot_titles=list(series))
    for col, values in enumerate(series.values(), start=1):
        fig.add_trace(go.Histogram(x=values, nbinsx=nbins), row=1, col=col)

    fig.update_layout(title=title, height=400, showlegend=False)
    return fig


def split_timeline(segments: pd.DataFrame, title: str) -> go.Figure:
    """Timeline of `segments` (columns: split, part, start, end): one row per split, one colour per part."""
    fig = px.timeline(segments, x_start="start", x_end="end", y="split", color="part", title=title)
    fig.update_yaxes(autorange="reversed", title_text="")   # first split on top
    fig.update_layout(height=350)
    return fig


def bar_chart(values: pd.Series, title: str, x_label: str) -> go.Figure:
    """Horizontal bars of `values` (index = labels), largest at the top."""
    values = values.sort_values()
    fig = go.Figure(go.Bar(x=values.values, y=values.index, orientation="h",
                           text=values.round(1), textposition="outside"))
    fig.update_layout(title=title, xaxis_title=x_label, height=max(300, 25 * len(values)))
    return fig


def line_chart(values: pd.Series, title: str, x_label: str, y_label: str) -> go.Figure:
    """Line of `values` against its index."""
    fig = go.Figure(go.Scatter(x=values.index, y=values.values, mode="lines"))
    fig.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label, height=350)
    return fig


def heatmap(matrix: pd.DataFrame, title: str) -> go.Figure:
    """Heatmap of a square matrix (e.g. correlations), with values from -1 to 1."""
    fig = px.imshow(matrix, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title=title, aspect="auto")
    fig.update_layout(height=800)
    return fig

# ----- Trends and seasonality (EDA 2.1) ----- #

def year_month_heatmap(counts: pd.DataFrame, title: str) -> go.Figure:
    """Heatmap of a year x month table of counts (rows = years, columns = months 1-12), values printed."""
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = px.imshow(counts.to_numpy(), x=[months[m - 1] for m in counts.columns], y=[str(y) for y in counts.index],
                    color_continuous_scale="Blues", text_auto=True, aspect="auto", title=title)
    fig.update_layout(height=60 + 34 * len(counts), coloraxis_colorbar_title="purchases")
    return fig


def rate_with_band(table: pd.DataFrame, title: str, x_label: str, y_label: str,
                   reference: float | None = None, smooth: pd.Series | None = None) -> go.Figure:
    """
    Rate per period with its confidence band (`table` columns: rate, low, high, in 0-1), an optional
    smoothed line (e.g. a 12-month rolling mean) and an optional dashed reference (e.g. the overall rate).
    """
    x = table.index
    fig = go.Figure([
        go.Scatter(x=x, y=table["high"] * 100, line=dict(width=0), showlegend=False, hoverinfo="skip"),
        go.Scatter(x=x, y=table["low"] * 100, fill="tonexty", line=dict(width=0), fillcolor="rgba(47,111,222,0.15)",
                   name="95% interval", hoverinfo="skip"),
        go.Scatter(x=x, y=table["rate"] * 100, mode="lines+markers", name="rate", line=dict(color="#2f6fde")),
    ])
    if smooth is not None:
        fig.add_trace(go.Scatter(x=smooth.index, y=smooth * 100, mode="lines", name="12-month mean",
                                 line=dict(color="#202124", width=2)))
    if reference is not None:
        fig.add_hline(y=reference * 100, line_dash="dash", line_color="#5f6368", annotation_text="overall")
    fig.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label, height=400)
    return fig


def stl_panels(stl_result, title: str) -> go.Figure:
    """The four parts of an STL decomposition (observed, trend, seasonal, residual) stacked, sharing the x axis."""
    parts = {"observed": stl_result.observed, "trend": stl_result.trend,
             "seasonal": stl_result.seasonal, "residual": stl_result.resid}
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=list(parts), vertical_spacing=0.06)
    for row, values in enumerate(parts.values(), start=1):
        kind = go.Bar if row == 4 else go.Scatter
        fig.add_trace(kind(x=values.index, y=values.values, showlegend=False), row=row, col=1)
    fig.update_layout(title=title, height=650)
    return fig


def acf_bars(acf_values, n_rows: int, title: str, highlight: tuple = ()) -> go.Figure:
    """Autocorrelation per lag (lag 0 left out), with the approximate 95% band of +-1.96/sqrt(n); `highlight` lags in blue."""
    lags = list(range(1, len(acf_values)))
    colors = ["#2f6fde" if lag in highlight else "#9aa0a6" for lag in lags]
    fig = go.Figure(go.Bar(x=lags, y=acf_values[1:], marker_color=colors))
    band = 1.96 / n_rows ** 0.5
    for y in (band, -band):
        fig.add_hline(y=y, line_dash="dash", line_color="#5f6368")
    fig.update_layout(title=title, xaxis_title="lag (months)", yaxis_title="autocorrelation", height=350)
    return fig


# ----- Explainability and open-ended analysis (notebooks/Explainability.ipynb) ----- #

def attribution_pairs(attributions: pd.DataFrame, title: str) -> go.Figure:
    """Side-by-side horizontal bars of two attribution methods (columns, e.g. SHAP and LIME) per feature (index)."""
    fig = go.Figure([go.Bar(y=attributions.index, x=attributions[method], name=method, orientation="h")
                     for method in attributions.columns])
    fig.update_layout(title=title, barmode="group", xaxis_title="share of the row's total |attribution| (signed)",
                      yaxis=dict(autorange="reversed"), height=max(300, 45 * len(attributions)))
    return fig


def reliability_curve(table: pd.DataFrame, title: str) -> go.Figure:
    """Mean predicted probability against the observed rate per bin (calibration_table), with the diagonal."""
    fig = go.Figure([
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect calibration", line=dict(dash="dash", color="grey")),
        go.Scatter(x=table["mean_predicted"], y=table["observed_rate"], mode="lines+markers", name="model",
                   text=[f"{n} purchases" for n in table["rows"]]),
    ])
    fig.update_layout(title=title, xaxis_title="mean predicted P(return)", yaxis_title="observed return rate",
                      xaxis_range=[0, 1], yaxis_range=[0, 1], height=450, width=520)
    return fig


def threshold_curves(sweep: pd.DataFrame, title: str, marks: dict[str, float] | None = None) -> go.Figure:
    """F1 (left axis) and the campaign's expected gain (right axis) per decision threshold, with marked thresholds."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=sweep.index, y=sweep["f1"], name="F1 (will return)"), secondary_y=False)
    fig.add_trace(go.Scatter(x=sweep.index, y=sweep["campaign_gain"], name="campaign expected gain (EUR)"),
                  secondary_y=True)
    for label, threshold in (marks or {}).items():
        fig.add_vline(x=threshold, line_dash="dot", annotation_text=label, annotation_position="top")
    fig.update_layout(title=title, xaxis_title="decision threshold on P(return)", height=420)
    fig.update_yaxes(title_text="F1", secondary_y=False)
    fig.update_yaxes(title_text="EUR", secondary_y=True)
    return fig


def value_heatmap(matrix: pd.DataFrame, title: str, value_format: str = ".0%", colour_scale: str = "Blues") -> go.Figure:
    """Heatmap of a grid of values (e.g. incentive cost x uplift), each value printed."""
    fig = px.imshow(matrix, text_auto=value_format, color_continuous_scale=colour_scale, aspect="auto", title=title,
                    x=[str(c) for c in matrix.columns], y=[str(i) for i in matrix.index])
    fig.update_layout(xaxis_title=matrix.columns.name, yaxis_title=matrix.index.name, height=380)
    return fig
